#!/usr/bin/env python3
"""Compare relaxed, enabled IMU loop-angle limits with the completed fixed-bag baseline."""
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
from zoneinfo import ZoneInfo

import numpy as np

from compare_decxin_bag import BAG, summarize_run, tracked_keyframes

WORKSPACE = Path(__file__).resolve().parents[1]
DEFAULT_BASELINE = Path('/home/gkk/decxin_comparison_072629_20261010_212216_44496')
ORIGINAL_LIMITS = [.008, .008, .349]
ENV_XY = 'ORB_SLAM3_IMU_LOOP_MAX_XY_RAD'
ENV_Z = 'ORB_SLAM3_IMU_LOOP_MAX_Z_RAD'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fields(line):
    return dict(re.findall(r'([a-z_]+)=([^\s]+)', line))


def gate_events(text):
    events = []
    for line in re.findall(r'DECXIN_IMU_LOOP_GATE ([^\n]+)', text):
        row = fields(line)
        events.append({'timestamp': float(row['timestamp']),
                       'current_kf': int(row['current_kf']), 'matched_kf': int(row['matched_kf']),
                       'phi_rad': [float(row[key]) for key in ['phi_x_rad', 'phi_y_rad', 'phi_z_rad']],
                       'limits_rad': [float(row['max_xy_rad']), float(row['max_xy_rad']), float(row['max_z_rad'])],
                       'gate_pass': bool(int(row['gate_pass']))})
    return events


def summarize(folder, limits, explicit_gate):
    result = summarize_run(folder)
    text = (folder/'runtime.log').read_text()
    events = gate_events(text)
    startup = [fields(line) for line in re.findall(r'DECXIN_IMU_LOOP_LIMITS ([^\n]+)', text)]
    if explicit_gate:
        if len(startup) != 1 or not np.allclose(
                [float(startup[0]['max_xy_rad']), float(startup[0]['max_z_rad'])],
                [limits[0], limits[2]], rtol=0, atol=1e-12):
            raise ValueError(f'Loop-limit startup verification failed: {folder}')
        if len(events) != result['loop_detections']:
            raise ValueError(f'Missing loop decision diagnostics: {folder}')
        for event in events:
            expected = bool(np.all(np.abs(event['phi_rad']) < np.array(limits)))
            if expected != event['gate_pass'] or not np.allclose(event['limits_rad'], limits, rtol=0, atol=1e-12):
                raise ValueError(f'Loop gate decision does not match requested limits: {folder}')
        completed = text.count('DECXIN_LOOP_CORRECTION_DONE ')
        if completed != sum(row['gate_pass'] for row in events):
            raise ValueError(f'Accepted loop correction did not finish: {folder}')
        result['loop_corrections_verified'] = completed
        result['applied_loops_exceeding_original_limits'] = sum(
            event['gate_pass'] and bool(np.any(np.abs(event['phi_rad']) >= np.array(ORIGINAL_LIMITS)))
            for event in events)
    result['loop_gate_events'] = events
    result['limits_rad'] = limits
    result['limits_deg'] = np.degrees(limits).tolist()
    if events:
        phi = np.abs(np.array([event['phi_rad'] for event in events]))
        result['loop_rotation_check'] = {
            'logged_corrections': len(phi),
            'absolute_components_deg_min_median_max': np.degrees(
                np.array([phi.min(0), np.median(phi, axis=0), phi.max(0)])).tolist(),
            'gate_components_deg': np.degrees(limits).tolist(),
            'gate_failures_per_axis': np.sum(phi >= np.array(limits), axis=0).tolist()}
    health = list(csv.DictReader((folder/'TrackingHealth.csv').open()))
    origin = float(health[0]['timestamp'])
    window = [r for r in health if 135 <= float(r['timestamp'])-origin <= 210]
    result['tracking_ok_fraction_135_to_210s'] = (
        sum(r['state'] == '2' and r['reset_pending'] == '0' for r in window)/len(window) if window else None)
    poses = np.loadtxt(folder/'KeyFrameTrajectory.txt', ndmin=2)
    good = tracked_keyframes(folder, poses)
    subset = poses[good & (poses[:, 0] >= origin+135) & (poses[:, 0] <= origin+210)]
    result['common_window_keyframes'] = {'count': len(subset), 'requested_window_s': [135, 210]}
    if len(subset) > 1:
        xyz = subset[:, 1:4]
        result['common_window_keyframes'].update(
            actual_window_s=(subset[[0, -1], 0]-origin).tolist(),
            extent_m=float(np.linalg.norm(np.ptp(xyz, axis=0))),
            world_axis_extent_m=np.ptp(xyz, axis=0).tolist(),
            height_span_m=float(np.ptp(xyz[:, 2])),
            path_length_m=float(np.linalg.norm(np.diff(xyz, axis=0), axis=1).sum()))
    return result


def report(output):
    spec = json.loads((output/'ExperimentInput.json').read_text())
    results = {}
    for case in spec['cases']:
        folder = Path(case['folder'])
        if (folder/'Map.osa').exists() and (folder/'TrackingSummary.json').exists():
            results[case['name']] = summarize(folder, case['limits_rad'], case['condition'] == 'relaxed')
    hashes = {r.get('processed_raw_stamp_sha256') for r in results.values()}
    valid = (len(results) == len(spec['cases']) and len(hashes) == 1 and None not in hashes
             and all(r['playback_complete'] and r['frames'] == r['selected_frames'] == r['acknowledged_frames']
                     for r in results.values()))
    result = {'bag': str(BAG), 'runs': results, 'identical_processed_images_verified': valid,
              'loop_gate_disabled': False, 'initialization_changed': False, 'ground_truth_available': False,
              'method': 'Two existing baseline runs and two fresh relaxed-limit runs, exact saved calibrations, '
                        'same full bag, same half-speed 15Hz lockstep replay, fresh atlases.',
              'caveats': ['Baselines were recorded previously; one run per condition, and threaded execution can vary.',
                          'Only the extra IMU loop rotation limits change; accepted corrections still preserve gravity and scale.',
                          'Trajectory extent and path length are diagnostics, not ground-truth error.',
                          'Saved trajectories select the largest surviving map. Plots exclude keyframes recorded without OK tracking.']}
    (output/'comparison.json').write_text(json.dumps(result, indent=2)+'\n')
    columns = ['run', 'loop_detections', 'loop_rejections', 'loop_corrections_inferred',
               'tracking_ok_fraction_10_to_213s', 'tracking_ok_fraction_135_to_210s',
               'low_motion_resets', 'visual_failure_early_imu_resets', 'tracked_keyframe_extent_m']
    with (output/'comparison.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns); writer.writeheader()
        for name, row in results.items():
            writer.writerow({'run': name, **{key: row.get(key) for key in columns[1:]}})
    os.environ.setdefault('MPLCONFIGDIR', '/tmp/decxin_mpl_config')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    fig, axes = plt.subplots(2, 2, figsize=(12, 10), constrained_layout=True)
    projected = []
    for axis, case in zip(axes.flat, spec['cases']):
        folder = Path(case['folder'])
        if case['name'] in results:
            poses = np.loadtxt(folder/'KeyFrameTrajectory.txt', ndmin=2)
            poses = poses[tracked_keyframes(folder, poses)]
            if len(poses) > 2:
                origin = float(next(csv.DictReader((folder/'TrackingHealth.csv').open()))['timestamp'])
                xyz = poses[:, 1:4]; xyz = xyz-xyz.mean(0)
                _, _, basis = np.linalg.svd(xyz, full_matrices=False)
                plane = xyz @ basis[:2].T
                axis.plot(*plane.T, color='0.7', lw=.6)
                axis.scatter(*plane.T, c=poses[:, 0]-origin, s=8, cmap='viridis', vmin=110, vmax=215)
                axis.scatter(*plane[0], c='green', s=40, label='first OK keyframe')
                axis.scatter(*plane[-1], c='red', s=40, label='last OK keyframe')
                axis.legend(fontsize=8); projected.append((axis, plane))
        axis.set_title(case['name']); axis.set_xlabel('Principal plane u (m)'); axis.set_ylabel('Principal plane v (m)')
        axis.set_aspect('equal'); axis.grid(alpha=.2)
    if projected:
        radius = max(float(np.ptp(plane, axis=0).max()) for _, plane in projected)*.56
        radius = max(radius, .1)
        for axis, plane in projected:
            center = (plane.max(0)+plane.min(0))/2
            axis.set_xlim(center[0]-radius, center[0]+radius); axis.set_ylim(center[1]-radius, center[1]+radius)
    fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(110, 215), cmap='viridis'),
                 ax=list(axes.flat), shrink=.8, label='Recorded seconds from first processed image')
    fig.suptitle('Only inertial loop rotation limits relaxed; independent map frames, equal metre scales\n'
                 'Final optimized keyframes recorded while tracking OK; no ground truth')
    fig.savefig(output/'trajectories.png', dpi=150); plt.close(fig)
    fig, axes = plt.subplots(4, 1, figsize=(14, 10), sharex=True, constrained_layout=True)
    for axis, case in zip(axes, spec['cases']):
        if case['name'] in results:
            rows = list(csv.DictReader((Path(case['folder'])/'TrackingHealth.csv').open()))
            stamps = np.array([float(r['timestamp']) for r in rows]); stamps -= stamps[0]
            axis.step(stamps, [int(r['state']) for r in rows], where='post', label='tracking')
            axis.plot(stamps, [int(r['imu_ba2']) for r in rows], label='BA2')
            for event in results[case['name']]['loop_gate_events']:
                if event['gate_pass']:
                    axis.axvline(event['timestamp']-float(rows[0]['timestamp']), color='green', alpha=.35)
        axis.set_title(case['name']); axis.set_yticks([0, 1, 2, 3, 4], ['no images', 'initializing', 'OK', 'recently lost', 'lost'])
        axis.grid(alpha=.2); axis.legend(loc='upper right')
    axes[-1].set_xlabel('Recorded seconds; green lines mark accepted relaxed-limit loops')
    fig.savefig(output/'tracking_states.png', dpi=150); plt.close(fig)
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True, constrained_layout=True)
    for axis, calibration in zip(axes, ['monitor', 'earlier']):
        for case in spec['cases']:
            if case['calibration'] != calibration or case['name'] not in results:
                continue
            folder = Path(case['folder'])
            origin = float(next(csv.DictReader((folder/'TrackingHealth.csv').open()))['timestamp'])
            poses = np.loadtxt(folder/'KeyFrameTrajectory.txt', ndmin=2)
            poses = poses[tracked_keyframes(folder, poses)]
            times = poses[:, 0]-origin
            selected = (times >= 135) & (times <= 210)
            if selected.any():
                z0 = np.interp(135, times, poses[:, 3])
                axis.plot(times[selected], poses[selected, 3]-z0, '.-', ms=3, lw=1, label=case['condition'])
            for event in results[case['name']]['loop_gate_events']:
                if event['gate_pass']:
                    axis.axvline(event['timestamp']-origin, color='green', alpha=.3)
        axis.set_title(calibration); axis.set_ylabel('Z relative to 135s (m)'); axis.grid(alpha=.25)
        if axis.has_data(): axis.legend()
    axes[-1].set_xlabel('Recorded seconds; green lines mark accepted relaxed-limit loops')
    fig.suptitle('Final optimized keyframe heights in the common evaluation window\n'
                 'These are corrected saved poses, not an online estimate trace; no ground truth')
    fig.savefig(output/'height_comparison.png', dpi=150); plt.close(fig)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, default=DEFAULT_BASELINE)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--max-xy-deg', type=float, default=2.)
    parser.add_argument('--max-z-deg', type=float, default=45.)
    parser.add_argument('--domain-id', type=int, default=95)
    parser.add_argument('--report-only', type=Path)
    args = parser.parse_args()
    if args.report_only:
        report(args.report_only.resolve()); return
    if not all(math.isfinite(v) and 0 < v <= 180 for v in [args.max_xy_deg, args.max_z_deg]):
        parser.error('Angle limits must be finite and in (0, 180] degrees')
    if not 0 <= args.domain_id <= 232:
        parser.error('ROS domain must be in [0, 232]')
    baseline = args.baseline.resolve()
    previous = json.loads((baseline/'ExperimentInput.json').read_text())
    if Path(previous['bag']).resolve() != BAG.resolve() or previous['loop_rejection_limits_changed']:
        raise ValueError('Expected the fixed-bag, original-limit baseline')
    root = Path(os.environ.get('ORB_SLAM3_ROOT', '/home/gkk/ORB_SLAM3'))
    source_manifest = json.loads((WORKSPACE/'backups/imu_loop_gate/source_manifest.json').read_text())
    if digest(root/'src/LoopClosing.cc') != source_manifest['proposed_loop_source_sha256']:
        raise ValueError('Prepared loop-limit patch is not installed')
    if previous['loop_closing_source_sha256'] != source_manifest['original_loop_source_sha256']:
        raise ValueError('Baseline loop implementation differs from the patched source')
    for name, expected in source_manifest['unchanged_native_source_sha256'].items():
        if digest(root/'src'/name) != expected:
            raise ValueError(f'Unexpected change outside loop limits: {name}')
    stamp = datetime.datetime.now(ZoneInfo('America/Los_Angeles')).strftime('%Y%m%d_%H%M%S')
    output = (args.output or WORKSPACE/f'tests/results/decxin_loop_limits_{stamp}_{os.getpid()}').resolve()
    output.mkdir(parents=True, exist_ok=False)
    calibration = output/'calibrations'; calibration.mkdir()
    limits = [math.radians(args.max_xy_deg)]*2+[math.radians(args.max_z_deg)]
    cases = []
    for name in ['monitor', 'earlier']:
        old = baseline/f'{name}_stereo_imu'
        manifest = json.loads((old/'PlaybackInput.json').read_text())
        if not manifest['playback_complete'] or manifest['playback_rate'] != .5 or manifest['tracking_max_fps'] != 15 or not manifest['lockstep']:
            raise ValueError(f'Incomplete or different playback baseline: {old}')
        shutil.copyfile(baseline/f'calibrations/{name}.yaml', calibration/f'{name}.yaml')
        cases.extend([
            {'name': f'{name}_baseline', 'condition': 'baseline', 'calibration': name, 'folder': str(old), 'limits_rad': ORIGINAL_LIMITS},
            {'name': f'{name}_relaxed', 'condition': 'relaxed', 'calibration': name, 'folder': str(output/f'{name}_relaxed'), 'limits_rad': limits}])
    spec = {'bag': str(BAG), 'baseline_comparison': str(baseline), 'cases': cases,
            'loop_gate_disabled': False, 'only_behavior_change': 'IMU loop rotation angle limits',
            'source_provenance': source_manifest, 'library_sha256': digest(root/'lib/libORB_SLAM3.so'),
            'settings_sha256': {name: digest(calibration/f'{name}.yaml') for name in ['monitor', 'earlier']},
            'environment': {ENV_XY: str(limits[0]), ENV_Z: str(limits[2])}}
    (output/'ExperimentInput.json').write_text(json.dumps(spec, indent=2)+'\n')
    print(f'Loop-limit experiment: {output}', flush=True)
    env = os.environ.copy(); env.update(spec['environment'])
    failures = []
    for case in cases:
        if case['condition'] != 'relaxed': continue
        command = ['bash', str(Path.home()/'test_slam_decxin_bag.sh'), str(BAG),
                   '--settings', str(calibration/f"{case['calibration']}.yaml"), '--sensor-mode', 'stereo-imu',
                   '--lockstep', '--headless', '--rate', '.5', '--max-fps', '15',
                   '--domain-id', str(args.domain_id), '--output', case['folder']]
        print(f"Starting {case['name']}: limits {np.degrees(limits).tolist()} degrees", flush=True)
        with (output/f"{case['name']}_player.log").open('w') as log:
            completed = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT)
        (output/f"{case['name']}_exit.json").write_text(json.dumps({'command': command, 'exit_status': completed.returncode}, indent=2)+'\n')
        if completed.returncode:
            failures.append(case['name']); print(f"FAILED {case['name']}", flush=True)
        else:
            if digest(Path(case['folder'])/'replay_settings.yaml') != digest(baseline/f"{case['calibration']}_stereo_imu/replay_settings.yaml"):
                raise ValueError('Replay calibration differs from baseline')
            summary = summarize(Path(case['folder']), limits, True)
            print(json.dumps({'run': case['name'], **{k: summary[k] for k in ['loop_detections', 'loop_rejections', 'loop_corrections_verified', 'tracking_ok_fraction_135_to_210s']}}), flush=True)
    summary = report(output)
    print(f'Comparison complete: {output}/comparison.csv\nTrajectories: {output}/trajectories.png', flush=True)
    if failures or not summary['identical_processed_images_verified']:
        raise SystemExit('Experiment incomplete or processed image timestamps differ')


if __name__ == '__main__':
    main()
