#!/usr/bin/env python3
"""Compare stereo and stereo-IMU with 0.9 keyframe redundancy on the fixed DECXIN bag."""
import argparse
import csv
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from zoneinfo import ZoneInfo

import numpy as np

from compare_decxin_bag import BAG, summarize_run, tracked_keyframes
from experiment_decxin_loop_limits import gate_events

WORKSPACE = Path(__file__).resolve().parents[1]
CALIBRATION = Path('/home/gkk/decxin_comparison_072629_20261010_212216_44496/calibrations/monitor.yaml')
REFERENCES = {
    'previous_monitor_stereo': Path('/home/gkk/decxin_comparison_072629_20261010_212216_44496/monitor_stereo'),
    'previous_monitor_relaxed': WORKSPACE/'tests/results/decxin_loop_limits_20261011_000705_87302/monitor_relaxed',
}
SOURCE_NAMES = ['Tracking.cc', 'LocalMapping.cc', 'Optimizer.cc', 'LoopClosing.cc', 'System.cc']
WINDOW = [135., 210.]
ENV_XY = 'ORB_SLAM3_IMU_LOOP_MAX_XY_RAD'
ENV_Z = 'ORB_SLAM3_IMU_LOOP_MAX_Z_RAD'


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            value.update(block)
    return value.hexdigest()


def culling_thresholds(path):
    source = Path(path).read_text()
    start = source.index('void LocalMapping::KeyFrameCulling()')
    opening = source.index('{', start)
    depth = 1
    end = opening+1
    while depth and end < len(source):
        depth += (source[end] == '{') - (source[end] == '}')
        end += 1
    if depth:
        raise ValueError('Cannot locate complete KeyFrameCulling function')
    body = source[opening:end]
    clean = re.sub(r'/\*.*?\*/|//[^\n]*', '', body, flags=re.S)
    assignments = re.findall(r'\bredundant_th\s*=\s*([^;]+);', clean)
    if not assignments:
        raise ValueError('No redundant_th assignments found in KeyFrameCulling')
    values = []
    for expression in assignments:
        try:
            values.append(float(expression.strip().rstrip('fF')))
        except ValueError as error:
            raise ValueError(f'Cannot verify redundant_th expression: {expression}') from error
    if not all(math.isclose(value, .9, rel_tol=0, abs_tol=1e-12) for value in values):
        raise ValueError(f'Every redundant_th assignment must be 0.9, found {values}')
    return {'assignments': values, 'function_source': source[start:end]}


def distribution(values):
    values = np.asarray(values, dtype=float)
    if not len(values):
        return {'count': 0, 'median': None, 'p95': None, 'maximum': None}
    return {'count': len(values), 'median': float(np.median(values)),
            'p95': float(np.percentile(values, 95)), 'maximum': float(values.max())}


def plane(xyz):
    xyz = np.asarray(xyz, dtype=float)
    if len(xyz) < 3:
        return None, None
    centred = xyz-xyz.mean(0)
    _, _, basis = np.linalg.svd(centred, full_matrices=False)
    for vector in basis:
        if vector[np.argmax(np.abs(vector))] < 0:
            vector *= -1
    projected = centred@basis.T
    return projected, {'rms_m': float(np.sqrt(np.mean(projected[:, 2]**2))),
                       'span_m': float(np.ptp(projected[:, 2])),
                       'meaning': 'Deviation from the trajectory best-fit plane; not ground-truth error or measured height'}


def verify_loop_log(text, limits):
    startup = re.findall(r'DECXIN_IMU_LOOP_LIMITS ([^\n]+)', text)
    if len(startup) != 1:
        raise ValueError(f'Expected one IMU loop-limit startup diagnostic, found {len(startup)}')
    fields = dict(re.findall(r'([a-z_]+)=([^\s]+)', startup[0]))
    actual = [float(fields['max_xy_rad']), float(fields['max_z_rad'])]
    if not np.allclose(actual, [limits[0], limits[2]], rtol=0, atol=1e-12):
        raise ValueError(f'Applied loop limits differ: {actual}')
    events = gate_events(text)
    if len(events) != text.count('*Loop detected'):
        raise ValueError('Missing loop gate diagnostics for a detected IMU loop')
    for event in events:
        expected = bool(np.all(np.abs(event['phi_rad']) < np.asarray(limits)))
        if expected != event['gate_pass'] or not np.allclose(event['limits_rad'], limits, rtol=0, atol=1e-12):
            raise ValueError('Loop gate diagnostic does not match requested angle limits')
    accepted = sum(event['gate_pass'] for event in events)
    completed = text.count('DECXIN_LOOP_CORRECTION_DONE ')
    if completed != accepted or text.count('BAD LOOP!!!') != len(events)-accepted:
        raise ValueError('IMU loop decisions and completed corrections disagree')
    return {'startup_verified': True, 'completed_corrections_verified': completed,
            'limits_rad': limits, 'limits_deg': np.degrees(limits).tolist(), 'events': events}


def summarize(folder, limits=None, verify_imu=False):
    result = summarize_run(folder)
    # The legacy helper describes original angle limits; use actual diagnostics here.
    result.pop('loop_rotation_check', None)
    rows = list(csv.DictReader((folder/'TrackingHealth.csv').open()))
    if not rows:
        raise ValueError(f'No tracking health rows: {folder}')
    origin = float(rows[0]['timestamp'])
    selected = [r for r in rows if WINDOW[0] <= float(r['timestamp'])-origin <= WINDOW[1]]
    common = {
        'requested_window_s': WINDOW, 'frames': len(selected),
        'tracking_ok_fraction': (sum(r['state'] == '2' and r['reset_pending'] == '0' for r in selected)/len(selected)
                                 if selected else None),
        'median_tracked_inliers': (float(np.median([int(r['tracked_inliers']) for r in selected])) if selected else None),
        'median_stereo_depths': (float(np.median([int(r['stereo_depths']) for r in selected])) if selected else None),
        'keyframes': 0,
    }
    identities = {(r['map_id'], r['init_kf_id']) for r in selected}
    common['continuous_single_map_tracking'] = bool(selected) and (
        common['tracking_ok_fraction'] == 1.0 and len(identities) == 1)
    path = folder/'KeyFrameTrajectory.txt'
    if path.exists() and path.stat().st_size:
        poses = np.loadtxt(path, ndmin=2)
        poses = poses[tracked_keyframes(folder, poses)]
        times = poses[:, 0]-origin
        chosen = poses[(times >= WINDOW[0]) & (times <= WINDOW[1])]
        common['keyframes'] = len(chosen)
        if len(chosen):
            common['actual_keyframe_window_s'] = (chosen[[0, -1], 0]-origin).tolist()
            common['keyframe_dt_s'] = distribution(np.diff(chosen[:, 0]))
            common['keyframe_step_m'] = distribution(np.linalg.norm(np.diff(chosen[:, 1:4], axis=0), axis=1))
            _, common['best_fit_plane'] = plane(chosen[:, 1:4])
            common['path_length_m'] = float(np.linalg.norm(np.diff(chosen[:, 1:4], axis=0), axis=1).sum())
        if (common['continuous_single_map_tracking'] and len(poses) > 2
                and times[0] <= WINDOW[0] and times[-1] >= WINDOW[1]):
            grid = np.arange(WINDOW[0], WINDOW[1]+.001, .5)
            uniform = np.column_stack([np.interp(grid, times, poses[:, axis]) for axis in [1, 2, 3]])
            _, common['uniform_0_5s_best_fit_plane'] = plane(uniform)
            common['uniform_0_5s_path_length_m'] = float(np.linalg.norm(np.diff(uniform, axis=0), axis=1).sum())
    result['common_window'] = common
    if verify_imu:
        result['loop_gate'] = verify_loop_log((folder/'runtime.log').read_text(), limits)
    result['settings_sha256'] = digest(folder/'replay_settings.yaml')
    return result


def validated_grid(folder, grid):
    """Interpolate final OK keyframes without crossing unhealthy tracking intervals."""
    rows = list(csv.DictReader((folder/'TrackingHealth.csv').open()))
    if not rows:
        raise ValueError(f'No tracking health rows: {folder}')
    origin = float(rows[0]['timestamp'])
    health_times = np.array([float(row['timestamp']) for row in rows])
    if np.any(np.diff(health_times) <= 0):
        raise ValueError(f'Tracking health timestamps are not strictly increasing: {folder}')
    xyz = np.full((len(grid), 3), np.nan)
    valid = np.zeros(len(grid), dtype=bool)
    edges = np.zeros(max(len(grid)-1, 0), dtype=bool)
    brackets = [None]*len(grid)
    reasons = ['not_bracketed_by_final_ok_keyframes']*len(grid)
    durations = np.full(len(grid), np.nan)
    path = folder/'KeyFrameTrajectory.txt'
    if not path.exists() or not path.stat().st_size:
        return xyz, valid, reasons, durations, edges
    poses = np.loadtxt(path, ndmin=2)
    poses = poses[tracked_keyframes(folder, poses)]
    if not len(poses):
        return xyz, valid, reasons, durations, edges
    times = poses[:, 0]
    if np.any(np.diff(times) <= 0):
        raise ValueError(f'Keyframe timestamps are not strictly increasing: {folder}')
    tolerance = .000004
    for index, seconds in enumerate(grid):
        target = origin+seconds
        right = int(np.searchsorted(times, target, side='left'))
        if right < len(times) and abs(times[right]-target) <= tolerance:
            left = right
        elif right > 0 and abs(times[right-1]-target) <= tolerance:
            left = right = right-1
        else:
            left = right-1
        if left < 0 or right >= len(times):
            continue
        start = int(np.searchsorted(health_times, times[left]-tolerance, side='left'))
        stop = int(np.searchsorted(health_times, times[right]+tolerance, side='right'))
        health = rows[start:stop]
        if (not health or abs(float(health[0]['timestamp'])-times[left]) > tolerance
                or abs(float(health[-1]['timestamp'])-times[right]) > tolerance):
            reasons[index] = 'health_does_not_cover_keyframe_bracket'
            continue
        if any(row['state'] != '2' or row['reset_pending'] != '0' for row in health):
            reasons[index] = 'non_ok_tracking_or_reset_in_keyframe_bracket'
            continue
        if len({(row['map_id'], row['init_kf_id']) for row in health}) != 1:
            reasons[index] = 'map_generation_changed_in_keyframe_bracket'
            continue
        duration = times[right]-times[left]
        weight = 0. if not duration else (target-times[left])/duration
        xyz[index] = (1-weight)*poses[left, 1:4]+weight*poses[right, 1:4]
        valid[index] = True
        reasons[index] = 'valid'
        durations[index] = duration
        brackets[index] = (start, stop)
    for index in np.flatnonzero(valid[:-1] & valid[1:]):
        # Also reject a brief loss between two otherwise valid sample brackets.
        health = rows[brackets[index][0]:brackets[index+1][1]]
        edges[index] = (all(row['state'] == '2' and row['reset_pending'] == '0' for row in health)
                        and len({(row['map_id'], row['init_kf_id']) for row in health}) == 1)
    return xyz, valid, reasons, durations, edges


def grid_geometry(grid, xyz, valid, edge_valid=None):
    """Keep the sample mask when accumulating length, so holes are never bridged."""
    adjacent = valid[:-1] & valid[1:]
    if edge_valid is not None:
        adjacent &= edge_valid
    _, plane_stats = plane(xyz[valid])
    steps = np.linalg.norm(xyz[1:]-xyz[:-1], axis=1)
    starts = np.flatnonzero(valid & ~np.r_[False, adjacent])
    ends = np.flatnonzero(valid & ~np.r_[adjacent, False])
    return {
        'valid_samples': int(valid.sum()), 'excluded_samples': int((~valid).sum()),
        'valid_grid_times_s': grid[valid].tolist(), 'excluded_grid_times_s': grid[~valid].tolist(),
        'best_fit_plane': plane_stats,
        'path_length_m': float(steps[adjacent].sum()),
        'connected_grid_edges': int(adjacent.sum()),
        'disconnected_grid_edges': int((~adjacent).sum()),
        'sampled_connected_duration_s': float(np.diff(grid)[adjacent].sum()),
        'continuous_sample_segments_s': [[float(grid[start]), float(grid[end])] for start, end in zip(starts, ends)],
    }


def paired_window_geometry(spec, results):
    grid = np.arange(WINDOW[0], WINDOW[1]+.001, .5)
    if any(case['name'] not in results for case in spec['cases']):
        return {'available': False, 'reason': 'Both fresh runs must finish successfully'}
    samples = {}
    for case in spec['cases']:
        name = case['name']
        xyz, valid, reasons, durations, edges = validated_grid(Path(case['folder']), grid)
        samples[name] = (xyz, valid, edges)
        own = grid_geometry(grid, xyz, valid, edges)
        own['excluded_sample_reasons'] = {str(float(time)): reason for time, reason, ok in zip(grid, reasons, valid) if not ok}
        own['interpolation_bracket_duration_s'] = distribution(durations[valid])
        results[name]['common_window']['validated_uniform_0_5s'] = own
    joint = np.logical_and.reduce([valid for _, valid, _ in samples.values()])
    joint_edges = np.logical_and.reduce([edges for _, _, edges in samples.values()])
    paired = {}
    for name, (xyz, _, _) in samples.items():
        paired[name] = grid_geometry(grid, xyz, joint, joint_edges)
        results[name]['common_window']['paired_uniform_0_5s'] = paired[name]
    return {
        'available': True, 'requested_window_s': WINDOW, 'grid_period_s': .5,
        'requested_samples': len(grid), 'joint_valid_samples': int(joint.sum()),
        'joint_valid_grid_times_s': grid[joint].tolist(), 'joint_excluded_grid_times_s': grid[~joint].tolist(),
        'joint_excluded_grid_edges_s': [[float(grid[index]), float(grid[index+1])]
                                       for index in np.flatnonzero(~joint_edges)],
        'runs': paired,
        'method': 'Same recorded-time grid in both fresh runs. Each sample must be bracketed by final keyframes '
                  'captured with tracking OK. Every health row between its bracketing keyframes must be OK, '
                  'without a pending reset or map-generation change. Both runs use the intersection of their valid samples. '
                  'Path length connects only adjacent valid grid indices and never bridges an excluded sample '
                  'or a tracking/map interruption between their interpolation brackets.',
        'caveats': ['These are interpolated final optimized keyframe camera centres, not online poses or ground truth.',
                    'The best-fit plane is fitted independently for each trajectory to the same joint sample times.',
                    'Excluded intervals are omitted from path length, so this is partial sampled length rather than the full-window distance.'],
    }


def make_plots(output, spec, results):
    os.environ.setdefault('MPLCONFIGDIR', '/tmp/decxin_mpl_config')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize

    fig, axes = plt.subplots(1, 2, figsize=(12, 6), constrained_layout=True)
    projected = []
    for axis, case in zip(axes, spec['cases']):
        name = case['name']; folder = Path(case['folder'])
        if name in results:
            path = folder/'KeyFrameTrajectory.txt'
            if path.exists() and path.stat().st_size:
                poses = np.loadtxt(path, ndmin=2)
                poses = poses[tracked_keyframes(folder, poses)]
                coords, _ = plane(poses[:, 1:4])
                if coords is not None:
                    origin = float(next(csv.DictReader((folder/'TrackingHealth.csv').open()))['timestamp'])
                    axis.plot(*coords[:, :2].T, color='0.7', lw=.7)
                    axis.scatter(*coords[:, :2].T, c=poses[:, 0]-origin, s=8, cmap='viridis', vmin=0, vmax=288.3)
                    axis.scatter(*coords[0, :2], c='green', s=40, label='first OK keyframe')
                    axis.scatter(*coords[-1, :2], c='red', s=40, label='last OK keyframe')
                    axis.legend(fontsize=8); projected.append((axis, coords[:, :2]))
        axis.set_title(name); axis.set_xlabel('Principal plane u (m)'); axis.set_ylabel('Principal plane v (m)')
        axis.set_aspect('equal'); axis.grid(alpha=.2)
    if projected:
        radius = max(.1, max(float(np.ptp(coords, axis=0).max()) for _, coords in projected)*.56)
        for axis, coords in projected:
            centre = (coords.max(0)+coords.min(0))/2
            axis.set_xlim(centre[0]-radius, centre[0]+radius); axis.set_ylim(centre[1]-radius, centre[1]+radius)
    fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(0, 288.3), cmap='viridis'),
                 ax=list(axes), shrink=.8, label='Recorded seconds from first processed image')
    fig.suptitle('Redundancy threshold 0.9 in both modes; fresh full-bag runs\n'
                 'Final optimized OK keyframes; independent principal planes, equal metre scales; no ground truth')
    fig.savefig(output/'trajectories.png', dpi=150); plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(14, 7), sharex=True, constrained_layout=True)
    for axis, case in zip(axes, spec['cases']):
        if case['name'] in results:
            rows = list(csv.DictReader((Path(case['folder'])/'TrackingHealth.csv').open()))
            origin = float(rows[0]['timestamp'])
            times = np.array([float(r['timestamp'])-origin for r in rows])
            axis.step(times, [int(r['state']) for r in rows], where='post', label='tracking', color='tab:blue')
            if case['sensor_mode'] == 'stereo-imu':
                flag_axis = axis.twinx()
                flag_axis.step(times, [int(r['imu_ba2']) for r in rows], where='post', color='tab:orange', label='BA2 reached')
                flag_axis.set_ylim(-.1, 1.1); flag_axis.set_yticks([0, 1], ['false', 'true'])
                flag_axis.set_ylabel('BA2 reached (boolean)', color='tab:orange')
                handles, labels = axis.get_legend_handles_labels()
                more, more_labels = flag_axis.get_legend_handles_labels()
                axis.legend(handles+more, labels+more_labels, loc='upper right')
                for event in results[case['name']]['loop_gate']['events']:
                    if event['gate_pass']:
                        axis.axvline(event['timestamp']-origin, color='green', alpha=.35)
            else:
                axis.legend(loc='upper right')
        axis.set_title(case['name']); axis.set_ylim(-.2, 4.2)
        axis.set_yticks([0, 1, 2, 3, 4], ['no images', 'initializing', 'OK', 'recently lost', 'lost'])
        axis.grid(alpha=.2)
    axes[-1].set_xlabel('Recorded seconds; green lines mark accepted IMU loops')
    fig.savefig(output/'tracking_states.png', dpi=150); plt.close(fig)


def report(output):
    spec = json.loads((output/'ExperimentInput.json').read_text())
    results, errors = {}, {}
    for case in spec['cases']:
        folder = Path(case['folder'])
        exit_path = output/f"{case['name']}_exit.json"
        exit_record = json.loads(exit_path.read_text()) if exit_path.exists() else {}
        if exit_record.get('exit_status') != 0 or not exit_record.get('inputs_unchanged_verified', False):
            errors[case['name']] = 'Run has not completed successfully'
            continue
        try:
            results[case['name']] = summarize(folder, spec['limits_rad'], case['sensor_mode'] == 'stereo-imu')
        except (ValueError, KeyError, OSError) as error:
            errors[case['name']] = str(error)
    digests = {row.get('processed_raw_stamp_sha256') for row in results.values()}
    valid = (len(results) == len(spec['cases']) and len(digests) == 1 and None not in digests and
             all(row['playback_complete'] and row['frames'] == row['selected_frames'] == row['acknowledged_frames'] and
                 row['selected_raw_stamp_sha256'] == row['processed_raw_stamp_sha256'] for row in results.values()))
    same_settings = len(results) == len(spec['cases']) and len({row['settings_sha256'] for row in results.values()}) == 1
    references = {}
    for name, location in spec.get('historical_references', {}).items():
        try:
            references[name] = summarize(Path(location))
        except (ValueError, KeyError, OSError) as error:
            references[name] = {'unavailable': str(error), 'result_directory': location}
    paired_geometry = paired_window_geometry(spec, results)
    result = {
        'bag': spec['bag'], 'runs': results, 'errors': errors,
        'identical_processed_images_verified': valid, 'identical_replay_settings_verified': same_settings,
        'common_window_continuous_tracking_verified': len(results) == len(spec['cases']) and all(
            row['common_window']['continuous_single_map_tracking'] for row in results.values()),
        'redundancy_threshold': .9, 'imu_loop_limits_rad': spec['limits_rad'],
        'ground_truth_available': False, 'historical_references': references,
        'paired_window_geometry': paired_geometry,
        'method': 'Two fresh full-bag atlases with the same library, monitor calibration and selected image timestamps; '
                  'stereo versus stereo-IMU, lockstep acknowledgements, 0.9 redundancy in all modes. '
                  'Previously relaxed IMU loop limits are retained.',
        'caveats': [
            'One run per mode; threaded execution can vary.',
            'Equal redundancy thresholds retain other native differences in keyframe insertion, temporal culling safeguards, optimization and loop correction.',
            'Saved trajectories select the largest surviving map; resets can discard earlier history.',
            'Geometry diagnostics and path smoothness do not establish ground-truth accuracy.',
            'Historical references used an earlier binary and are context, not fresh paired trials.',
            'BA2 is a stage-reached flag, not an indication that bundle adjustment is currently running.',
        ],
    }
    (output/'comparison.json').write_text(json.dumps(result, indent=2)+'\n')
    columns = ['run', 'frames', 'ok_fraction', 'tracking_ok_fraction_10_to_213s', 'low_motion_resets',
               'active_map_reset_completions', 'visual_failure_early_imu_resets', 'longest_same_map_tracking_s',
               'loop_detections', 'loop_rejections', 'loop_corrections_inferred', 'optimized_keyframe_poses',
               'keyframes_captured_while_tracking_ok', 'common_window_keyframes', 'common_window_ok_fraction',
               'common_window_median_kf_dt_s', 'common_window_median_kf_step_m', 'common_window_plane_rms_m',
               'common_window_uniform_plane_rms_m', 'paired_window_valid_samples',
               'paired_window_plane_rms_m', 'paired_window_path_length_m', 'tracking_median_ms', 'tracking_p95_ms']
    with (output/'comparison.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns); writer.writeheader()
        for name, row in results.items():
            common = row['common_window']
            values = {key: row.get(key) for key in columns[1:]}
            values.update(
                common_window_keyframes=common['keyframes'], common_window_ok_fraction=common['tracking_ok_fraction'],
                common_window_median_kf_dt_s=common.get('keyframe_dt_s', {}).get('median'),
                common_window_median_kf_step_m=common.get('keyframe_step_m', {}).get('median'),
                common_window_plane_rms_m=(common.get('best_fit_plane') or {}).get('rms_m'),
                common_window_uniform_plane_rms_m=(common.get('uniform_0_5s_best_fit_plane') or {}).get('rms_m'),
                paired_window_valid_samples=common.get('paired_uniform_0_5s', {}).get('valid_samples'),
                paired_window_plane_rms_m=(common.get('paired_uniform_0_5s', {}).get('best_fit_plane') or {}).get('rms_m'),
                paired_window_path_length_m=common.get('paired_uniform_0_5s', {}).get('path_length_m'),
                tracking_median_ms=row['tracking_time_ms']['median'], tracking_p95_ms=row['tracking_time_ms']['p95'])
            writer.writerow({'run': name, **values})
    make_plots(output, spec, results)
    return result


def check_stable(spec):
    for filename, expected in spec['file_sha256'].items():
        if digest(filename) != expected:
            raise ValueError(f'Experiment input changed during the paired runs: {filename}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, help='New result directory (default: workspace tests/results)')
    parser.add_argument('--report-only', type=Path, help='Rebuild summaries and plots without replaying')
    parser.add_argument('--domain-id', type=int, default=96)
    parser.add_argument('--rate', type=float, default=.5)
    parser.add_argument('--max-fps', type=float, default=15.)
    parser.add_argument('--max-xy-deg', type=float, default=2.)
    parser.add_argument('--max-z-deg', type=float, default=45.)
    parser.add_argument('--export-pcd', action='store_true', help='Export coloured Map_color.pcd for both finished maps')
    args = parser.parse_args()
    if args.report_only:
        result = report(args.report_only.expanduser().resolve())
        if result['errors'] or not result['identical_processed_images_verified'] or not result['identical_replay_settings_verified']:
            raise SystemExit('Comparison incomplete or validation failed; inspect comparison.json')
        return
    if not 0 <= args.domain_id <= 232:
        parser.error('ROS domain must be in [0, 232]')
    if not all(math.isfinite(value) and value > 0 for value in [args.rate, args.max_fps]):
        parser.error('rate and max-fps must be positive finite numbers')
    if not all(math.isfinite(value) and 0 < value <= 180 for value in [args.max_xy_deg, args.max_z_deg]):
        parser.error('Angle limits must be finite and in (0, 180] degrees')
    root = Path(os.environ.get('ORB_SLAM3_ROOT', '/home/gkk/ORB_SLAM3')).expanduser().resolve()
    library = root/'lib/libORB_SLAM3.so'
    source = root/'src/LocalMapping.cc'
    thresholds = culling_thresholds(source)
    if not library.is_file() or library.stat().st_mtime_ns < source.stat().st_mtime_ns:
        raise ValueError('Rebuild native ORB_SLAM3 first: its library is older than LocalMapping.cc')
    installation = Path(os.environ.get('ROS_INSTALL', str(WORKSPACE/'install_decxin'))).expanduser().resolve()
    node = installation/'orbslam3_decxin/lib/orbslam3_decxin/orbslam3_decxin_node'
    if not node.is_file():
        node = installation/'lib/orbslam3_decxin/orbslam3_decxin_node'
    if not BAG.is_dir() or not CALIBRATION.is_file() or not node.is_file():
        raise ValueError('Missing fixed bag, saved monitor calibration or installed DECXIN node')
    stamp = datetime.datetime.now(ZoneInfo('America/Los_Angeles')).strftime('%Y%m%d_%H%M%S')
    output = (args.output or WORKSPACE/f'tests/results/decxin_redundancy_09_{stamp}_{os.getpid()}').expanduser().resolve()
    if output.exists():
        if not output.is_dir() or {path.name for path in output.iterdir()} != {'build_provenance'}:
            raise ValueError('Output already exists; only a directory containing solely build_provenance may be reused')
    else:
        output.mkdir(parents=True, exist_ok=False)
    calibration = output/'calibrations/monitor.yaml'; calibration.parent.mkdir()
    shutil.copyfile(CALIBRATION, calibration)
    (output/'KeyFrameCulling.cc.txt').write_text(thresholds.pop('function_source')+'\n')
    limits = [math.radians(args.max_xy_deg)]*2+[math.radians(args.max_z_deg)]
    files = [root/'src'/name for name in SOURCE_NAMES]+[library, node, calibration]
    spec = {
        'bag': str(BAG), 'native_root': str(root), 'calibration_source': str(CALIBRATION),
        'redundancy_threshold_verification': thresholds, 'limits_rad': limits,
        'playback_rate': args.rate, 'tracking_max_fps': args.max_fps, 'lockstep': True,
        'export_pcd_requested': args.export_pcd,
        'ros_domain_id': args.domain_id, 'library_sha256': digest(library), 'node_sha256': digest(node),
        'settings_sha256': digest(calibration), 'file_sha256': {str(path): digest(path) for path in files},
        'cases': [{'name': name, 'sensor_mode': mode, 'folder': str(output/name)}
                  for name, mode in [('monitor_stereo', 'stereo'), ('monitor_stereo_imu', 'stereo-imu')]],
        'environment': {ENV_XY: str(limits[0]), ENV_Z: str(limits[2])},
        'historical_references': {name: str(path) for name, path in REFERENCES.items()},
    }
    (output/'ExperimentInput.json').write_text(json.dumps(spec, indent=2)+'\n')
    print(f'Redundancy comparison: {output}', flush=True)
    print(f'Both modes use 0.9 redundancy; IMU loop limits: {np.degrees(limits).tolist()} degrees', flush=True)
    env = os.environ.copy(); env.update(spec['environment'])
    env.update(ROS_WS=str(WORKSPACE), ROS_INSTALL=str(installation), ORB_SLAM3_ROOT=str(root))
    env.setdefault('OMP_NUM_THREADS', '4')
    failures = []
    for case in spec['cases']:
        check_stable(spec)
        command = ['bash', str(WORKSPACE/'test_slam_decxin_bag.sh'), str(BAG),
                   '--settings', str(calibration), '--sensor-mode', case['sensor_mode'],
                   '--lockstep', '--headless', '--rate', str(args.rate), '--max-fps', str(args.max_fps),
                   '--domain-id', str(args.domain_id), '--output', case['folder']]
        print(f"Starting {case['name']}", flush=True)
        with (output/f"{case['name']}_player.log").open('w') as log:
            completed = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT)
        exit_record = {'command': command, 'exit_status': completed.returncode}
        try:
            check_stable(spec)
            exit_record['inputs_unchanged_verified'] = True
        except (ValueError, OSError) as error:
            exit_record.update(inputs_unchanged_verified=False, validation_error=str(error))
        (output/f"{case['name']}_exit.json").write_text(json.dumps(exit_record, indent=2)+'\n')
        if completed.returncode or not exit_record['inputs_unchanged_verified']:
            failures.append(case['name'])
            print(f"FAILED {case['name']}; inspect its player log and runtime.log", flush=True)
            if not exit_record['inputs_unchanged_verified']:
                break
        else:
            print(f"Finished {case['name']}", flush=True)
    if args.export_pcd:
        for case in spec['cases']:
            if case['name'] in failures or not (Path(case['folder'])/'Map.osa').is_file():
                continue
            print(f"Exporting coloured PCD: {case['name']}", flush=True)
            command = [sys.executable, str(WORKSPACE/'tools/export_decxin_map.py'), case['folder']]
            with (output/f"{case['name']}_export.log").open('w') as log:
                completed = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT)
            (output/f"{case['name']}_export_exit.json").write_text(json.dumps(
                {'command': command, 'exit_status': completed.returncode}, indent=2)+'\n')
            if completed.returncode:
                failures.append(case['name'])
                print(f"FAILED PCD export for {case['name']}; inspect its export log", flush=True)
    result = report(output)
    print(f'Comparison complete: {output}/comparison.csv\nTrajectory plots: {output}/trajectories.png', flush=True)
    if failures or result['errors'] or not result['identical_processed_images_verified'] or not result['identical_replay_settings_verified']:
        raise SystemExit('Comparison incomplete or validation failed; inspect comparison.json')


if __name__ == '__main__':
    try:
        main()
    except (ValueError, KeyError, OSError, subprocess.SubprocessError) as error:
        raise SystemExit(f'Experiment failed: {error}')
