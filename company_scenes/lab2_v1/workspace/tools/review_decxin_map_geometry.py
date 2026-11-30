#!/usr/bin/env python3
"""Compare DECXIN geometry in its native metric frames, without ground truth.

Requires exported Map_xyz.pcd plus saved camera/keyframe TUM trajectories.
Outputs measurements and equal-unit projections. PCA describes the carried
camera's motion plane, not a measured floor. It never rescales or rewrites maps.
"""
import argparse
import json
import os
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src/uav_super_bridge/scripts'))
from pcd_planning_core import DEFAULT_PHYSICAL_RADIUS, DEFAULT_ROBOT_RADIUS, load_pcd
from plot_decxin_map_trajectory import camera_in_map_frame

STEREO = ROOT/'output_decxin/decxin_bag_20261015_075402_593_cut_0s_140s_slam_20261019_070108_163693_stereo_only_140s'
IMU = ROOT/'output_decxin/decxin_bag_20261015_075402_593_slam_20261018_004538_40673_loop_relaxed_IMU'
OPTICAL_VIEW = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]])


def motion_plane(points):
    centered = points-points.mean(axis=0)
    values, vectors = np.linalg.eigh(centered.T@centered/len(centered))
    normal = vectors[:, 0]
    if normal[2] < 0:
        normal = -normal
    return {'normal': normal.tolist(), 'tilt_to_xy_deg': float(np.degrees(np.arccos(np.clip(normal[2], -1, 1)))),
            'rms_distance_m': float(np.sqrt(max(values[0], 0))),
            'interpretation': 'Camera motion-plane diagnostic; not an identified floor plane'}


def review(run, display):
    cloud = load_pcd(run/'Map_xyz.pcd')
    camera = np.loadtxt(run/'CameraTrajectory.txt')
    keyframes = np.loadtxt(run/'KeyFrameTrajectory.txt')
    positions, residual = camera_in_map_frame(camera, keyframes)
    step = np.linalg.norm(np.diff(positions, axis=0), axis=1)
    dt = np.diff(camera[:, 0])
    nearest = cKDTree(cloud).query(positions)[0]
    summary = json.loads((run/'TrackingSummary.json').read_text())
    settings = cv2.FileStorage(str(run/'replay_settings.yaml'), cv2.FILE_STORAGE_READ)
    baseline = settings.getNode('Camera.bf').real()/settings.getNode('Camera.fx').real()
    settings.release()
    values = {'directory': str(run), 'map_points': len(cloud), 'keyframes': len(keyframes),
              'recording_duration_s': summary['duration_s'], 'tracking_ok_fraction': summary['ok_fraction'],
              'camera_poses': len(camera), 'camera_duration_s': float(camera[-1, 0]-camera[0, 0]),
              'camera_to_keyframe_frame_conversion_max_error_m': residual,
              'native_cloud_bounds_m': [cloud.min(0).tolist(), cloud.max(0).tolist()],
              'native_cloud_1_99_percentile_bounds_m': np.percentile(cloud, [1, 99], axis=0).tolist(),
              'native_camera_motion_plane': motion_plane(positions),
              'display_camera_motion_plane': motion_plane(positions@display.T),
              'raw_trajectory_length_m': float(step.sum()),
              'trajectory_length_excluding_steps_over_half_m_and_gaps_over_quarter_s_m': float(step[(step<=.5)&(dt>0)&(dt<=.25)].sum()),
              'maximum_adjacent_camera_position_jump_m': float(step.max()),
              'adjacent_camera_position_jumps_over_half_m': int(np.count_nonzero(step>.5)),
              'stereo_baseline_from_bf_over_fx_m': baseline,
              'camera_nearest_landmark_quantiles_m': dict(zip(['min','p10','p50','p90','p99','max'],
                  map(float, np.percentile(nearest, [0,10,50,90,99,100])))),
              'camera_positions_clear_of_body_buffer_and_voxel_fraction': float(np.mean(nearest > DEFAULT_ROBOT_RADIUS+np.sqrt(3)*.05)),
              'absolute_scale_verified': False}
    return values, cloud, camera[:, 0], positions


def shared_scale(a_times, a_positions, b_times, b_positions):
    right = np.clip(np.searchsorted(b_times, a_times), 0, len(b_times)-1)
    left = np.maximum(right-1, 0)
    indices = np.where(abs(b_times[left]-a_times)<abs(b_times[right]-a_times), left, right)
    valid = abs(b_times[indices]-a_times)<.003
    x, y = a_positions[valid], b_positions[indices[valid]]
    if len(x)<10:
        raise ValueError('Insufficient shared timestamps for relative-scale comparison')
    xm, ym = x.mean(0), y.mean(0)
    u, singular, vt = np.linalg.svd((y-ym).T@(x-xm)/len(x))
    parity = np.eye(3)
    parity[-1, -1] = np.linalg.det(u@vt)
    rotation = u@parity@vt
    scale = np.trace(np.diag(singular)@parity)/np.mean(np.sum((x-xm)**2, axis=1))
    residual = np.linalg.norm(scale*(x-xm)@rotation.T+ym-y, axis=1)
    return {'matched_camera_timestamps': len(x), 'imu_over_stereo_similarity_scale': float(scale),
            'similarity_fit_rms_m': float(np.sqrt(np.mean(residual**2))),
            'residual_median_m': float(np.median(residual)),
            'interpretation': 'Relative consistency diagnostic only; drift and common calibration errors remain. No map rescaling applied.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stereo-run', type=Path, default=STEREO)
    parser.add_argument('--imu-run', type=Path, default=IMU)
    parser.add_argument('--output-dir', type=Path, default=ROOT/'tests/results/decxin_map_review_20261019')
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stereo, stereo_cloud, stereo_time, stereo_xyz = review(args.stereo_run, OPTICAL_VIEW)
    imu, imu_cloud, imu_time, imu_xyz = review(args.imu_run, np.eye(3))
    report = {'stereo': stereo, 'imu': imu,
              'shared_timestamps': shared_scale(stereo_time, stereo_xyz, imu_time, imu_xyz),
              'uav_model': {'dimensions_m': [.5,.5,1.], 'physical_bounding_sphere_radius_m': DEFAULT_PHYSICAL_RADIUS,
                            'safety_buffer_m': .15, 'body_and_buffer_radius_m': DEFAULT_ROBOT_RADIUS,
                            'effective_collision_radius_m': DEFAULT_ROBOT_RADIUS+np.sqrt(3)*.05,
                            'previous_displayed_radius_m': 1.0},
              'decision': 'Use largest retained IMU-initialized map ID 0, native XYZ with Z up, for geometric simulation. Keep all original points, including outliers, in collision queries. Crop initial view only. No scale correction applied.',
              'limits': ['No trajectory or distance ground truth.', 'Calibration monitor size was assumed, not measured; physical metric scale is provisional.',
                         'Motion-plane tilt is not proof of floor identification; native Z=0 is not a verified floor elevation.',
                         'IMU map has large pose jumps and extreme far landmarks; improved orientation does not establish geometric accuracy.',
                         'A handheld camera path does not establish full UAV body clearance. Sparse landmarks do not establish observed free space.']}
    (args.output_dir/'geometry_review.json').write_text(json.dumps(report, indent=2)+'\n')
    os.environ.setdefault('MPLCONFIGDIR', '/tmp/decxin_matplotlib')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(2, 3, figsize=(16, 10))
    for row, (cloud, positions, transform, label) in enumerate([
            (stereo_cloud, stereo_xyz, OPTICAL_VIEW, 'Stereo current view X,Z,-Y'),
            (imu_cloud, imu_xyz, np.eye(3), 'IMU native XYZ; Z up')]):
        cloud, positions = cloud@transform.T, positions@transform.T
        low, high = np.percentile(cloud, [1,99], axis=0)
        shown = cloud[np.all((cloud>=low)&(cloud<=high), axis=1)]
        shown = shown[::max(1,len(shown)//40000)]
        positions = positions.copy()
        breaks = np.r_[False, np.linalg.norm(np.diff(positions,axis=0),axis=1)>.5]
        positions[breaks] = np.nan
        for col, (i,j) in enumerate([(0,1),(0,2),(1,2)]):
            ax = axes[row,col]
            ax.scatter(shown[:,i],shown[:,j],c=shown[:,2],s=.3,cmap='viridis',alpha=.5,rasterized=True)
            ax.plot(positions[:,i],positions[:,j],c='tomato',lw=.6)
            # Frame failures should not dominate the office comparison view.
            ax.set_xlim(low[i]-.5, high[i]+.5); ax.set_ylim(low[j]-.5,high[j]+.5)
            ax.set_aspect('equal',adjustable='box');ax.grid(alpha=.2)
            ax.set_xlabel('XYZ'[i]+' (m)');ax.set_ylabel('XYZ'[j]+' (m)');ax.set_title(label+'; '+('XY','XZ','YZ')[col])
    figure.suptitle('Saved map + recorded camera trajectory; equal metric units; 1–99% cloud view bounds\n'
                    'Motion gaps/jumps are broken. Native outliers and pose failures remain in the source data.',fontsize=11)
    figure.tight_layout(rect=[0,0,1,.94]);figure.savefig(args.output_dir/'map_trajectory_comparison.png',dpi=150);plt.close(figure)
    print(json.dumps({'relative_scale':report['shared_timestamps'], 'body':report['uav_model'],
                      'stereo_display_tilt_deg':stereo['display_camera_motion_plane']['tilt_to_xy_deg'],
                      'imu_native_tilt_deg':imu['native_camera_motion_plane']['tilt_to_xy_deg']},indent=2))


if __name__=='__main__':
    main()
