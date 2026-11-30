#!/usr/bin/env python3
"""Audit existing initialization histories and visual/gyro rotation consistency.

Reads saved atlases and the original ROS2 bag; starts no ROS nodes and changes
no calibration or SLAM thresholds. Final optimized poses/biases are diagnostics,
not a reconstruction of the estimates present during the original initialization.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import re
import subprocess

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from check_decxin_camera_imu import integrated_gyro, summary
from export_decxin_map import sha256
from replay_decxin_bag import Bag
from view_decxin_map import build_viewer


def initialization_history(folder):
    rows = list(csv.DictReader((folder/'TrackingHealth.csv').open()))
    origin = float(rows[0]['timestamp'])
    generations = {}
    for row in rows:
        identity = row['map_id']+'/'+row['init_kf_id']
        if identity not in generations:
            generations[identity] = dict(identity=identity, start_s=float(row['timestamp'])-origin,
                                         end_s=None, first_imu_s=None, first_ba1_s=None, first_ba2_s=None)
        current = generations[identity]
        current['end_s'] = float(row['timestamp'])-origin
        for flag, key in [('imu_initialized','first_imu_s'), ('imu_ba1','first_ba1_s'), ('imu_ba2','first_ba2_s')]:
            if row[flag] == '1' and current[key] is None:
                current[key] = float(row['timestamp'])-origin
    text = (folder/'runtime.log').read_text()
    low_motion = np.array([(float(a),float(b)) for a,b in re.findall(
        r'Not enough motion for initializing.*translation=([\d.e+-]+)m, initialization=([\d.e+-]+)s', text)])
    return {'health_origin_s': origin, 'generations':list(generations.values()),
            'generations_reaching_ba2':[g for g in generations.values() if g['first_ba2_s'] is not None],
            'low_motion_resets':len(low_motion),
            'low_motion_translation_m':summary(low_motion[:,0]) if len(low_motion) else None,
            'low_motion_mTinit_s':summary(low_motion[:,1]) if len(low_motion) else None,
            'early_visual_loss_resets':text.count('IMU is not or recently initialized.'),
            'timestamp_jumps':text.count('Timestamp jump detected'),
            'stereo_acceleration_gate_waits':text.count('not enough acceleration'),
            'preintegration_unavailable_messages':text.count('not IMU meas'),
            'end_viba1_messages':text.count('end VIBA 1'), 'end_viba2_messages':text.count('end VIBA 2')}


def camera_intervals(table, origin):
    good = table[(table['tracking_ok']==1) & (table['timestamp']>=origin+12) & (table['timestamp']<=origin+210)]
    rotations = Rotation.from_quat(np.column_stack([good[k] for k in ['qx','qy','qz','qw']])).as_matrix()
    stamps = good['timestamp']
    starts, ends, vectors = [], [], []
    last = -float('inf')
    for i, stamp in enumerate(stamps):
        if stamp-last < .5:
            continue
        j = int(np.argmin(abs(stamps-(stamp+.5))))
        if j <= i or not .3 <= stamps[j]-stamp <= .8 or np.max(np.diff(stamps[i:j+1])) > .5:
            continue
        starts.append(stamp); ends.append(stamps[j]); last = stamp
        vectors.append(Rotation.from_matrix(rotations[i].T@rotations[j]).as_rotvec())
    return np.array(starts), np.array(ends), np.array(vectors)


def rotation_audit(table, settings, origin, imu_stamps, omega):
    starts, ends, camera_vectors = camera_intervals(table, origin)
    if len(starts) < 20:
        return {'usable_intervals':len(starts), 'sufficient_intervals':False}, None
    storage = cv2.FileStorage(str(settings), cv2.FILE_STORAGE_READ)
    rbc = Rotation.from_matrix(storage.getNode('Tbc').mat()[:3,:3]).as_matrix()
    configured_shift = storage.getNode('Camera.timeshift').real()
    storage.release()
    predicted = camera_vectors@rbc.T
    train = np.arange(len(starts)) < int(.7*len(starts))
    test = ~train
    dt = ends-starts

    def gyro_deltas(bias, shift=configured_shift):
        interpolation, base_ns, _ = integrated_gyro(imu_stamps, omega, np.asarray(bias))
        base = base_ns/1e9
        def evaluate(candidate_shift):
            a = starts-base + candidate_shift-configured_shift
            b = ends-base + candidate_shift-configured_shift
            return (interpolation(a).inv()*interpolation(b)).as_rotvec()
        return evaluate

    def residual(vectors, prediction=predicted):
        return np.degrees((Rotation.from_rotvec(prediction).inv()*Rotation.from_rotvec(vectors)).magnitude())

    raw_evaluate = gyro_deltas(np.zeros(3))
    raw_vectors = raw_evaluate(configured_shift)
    raw_error = residual(raw_vectors)
    # Small-interval approximation for diagnosis; evaluate the result with exact
    # gyro reintegration below. Fit on earlier data, validate on later data.
    fit = least_squares(lambda bias: ((raw_vectors[train]-predicted[train])-dt[train,None]*bias).ravel(),
                        np.zeros(3), loss='soft_l1', f_scale=np.deg2rad(.25))
    fitted_bias = fit.x
    fitted_evaluate = gyro_deltas(fitted_bias)
    fitted_error = residual(fitted_evaluate(configured_shift))
    native_bias = None
    native_error = None
    inertial = table[(table['imu']==1) & (table['tracking_ok']==1)]
    bias_summary = {}
    if len(inertial):
        bg = np.column_stack([inertial[k] for k in ['bgx','bgy','bgz']])
        ba = np.column_stack([inertial[k] for k in ['bax','bay','baz']])
        native_bias = np.median(bg,axis=0)
        native_error = residual(gyro_deltas(native_bias)(configured_shift))
        bias_summary = {'final_optimized_gyro_bias_rad_s_axis_min_median_max':np.array([bg.min(0),native_bias,bg.max(0)]).tolist(),
                        'final_optimized_accel_bias_m_s2_axis_min_median_max':np.array([ba.min(0),np.median(ba,axis=0),ba.max(0)]).tolist(),
                        'final_optimized_gyro_bias_norm_rad_s':summary(np.linalg.norm(bg,axis=1)),
                        'final_optimized_accel_bias_norm_m_s2':summary(np.linalg.norm(ba,axis=1))}
    moving = np.linalg.norm(camera_vectors,axis=1) > np.deg2rad(1)
    singular = np.linalg.svd(camera_vectors[moving],compute_uv=False) if moving.sum()>=3 else np.zeros(3)
    ratios = singular/max(singular[0],1e-12)
    profiles = []
    for shift in np.unique(np.r_[np.linspace(-.1,.1,101), configured_shift]):
        errors = residual(fitted_evaluate(shift))
        profiles.append({'shift_s':float(shift), 'train_median_deg':float(np.median(errors[train])),
                         'heldout_median_deg':float(np.median(errors[test]))})
    best = min(profiles,key=lambda row:row['train_median_deg'])
    # A separate rotation-only hand-eye diagnostic. Limited motion can make this
    # estimate weak even when the optimizer returns a perfectly valid rotation.
    rotation_fit, _ = Rotation.align_vectors((raw_vectors-dt[:,None]*fitted_bias)[train], camera_vectors[train])
    aligned = camera_vectors@rotation_fit.as_matrix().T
    alignment_error = residual(fitted_evaluate(configured_shift),aligned)
    result = {'usable_intervals':len(starts), 'sufficient_intervals':True,
              'time_window_s':[float(starts[0]-origin),float(ends[-1]-origin)],
              'interval_duration_s':summary(dt), 'training_intervals':int(train.sum()), 'heldout_intervals':int(test.sum()),
              'rotation_excitation_singular_values':singular.tolist(), 'rotation_excitation_ratios':ratios.tolist(),
              'configured_rectified_camera_to_imu_rotation':rbc.tolist(), 'configured_shift_s':configured_shift,
              'raw_gyro_rotation_error_deg':summary(raw_error),
              'effective_constant_bias_fit_rad_s':fitted_bias.tolist(),
              'bias_fit_heldout_error_deg':summary(fitted_error[test]),
              'raw_heldout_error_deg':summary(raw_error[test]),
              'native_final_bias_heldout_error_deg':summary(native_error[test]) if native_error is not None else None,
              'bias_fit_and_rotation_fit_heldout_error_deg':summary(alignment_error[test]),
              'fitted_camera_to_imu_rotation_change_deg':float(np.degrees((rotation_fit*Rotation.from_matrix(rbc).inv()).magnitude())),
              'lag_profile_with_effective_bias':profiles, 'best_training_grid_shift':best,
              'bias_statistics':bias_summary,
              'caveats':['Final optimized keyframe poses are an imperfect visual reference; accepted loops/BA have already modified them.',
                         'Fitted effective bias and rotation are diagnostics, not a replacement calibration or measured sensor bias.',
                         'Chronological training/heldout split checks consistency but is not independent ground truth.',
                         'Poor multi-axis excitation and calibration errors can confound lag, mounting rotation and bias.']}
    plot = {'time_s':(starts-origin).tolist(), 'raw_error_deg':raw_error.tolist(),
            'fitted_bias_error_deg':fitted_error.tolist(), 'native_bias_error_deg':native_error.tolist() if native_error is not None else None}
    return result, plot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('comparison',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    source=args.comparison.resolve();output=args.output.resolve();output.mkdir(parents=True,exist_ok=True)
    comparison=json.loads((source/'comparison.json').read_text())
    root=Path(os.environ.get('ORB_SLAM3_ROOT','/home/gkk/ORB_SLAM3'))
    binary=build_viewer(root)
    frames={};histories={}
    for name,run in comparison['runs'].items():
        folder=Path(run['result_directory']);directory=output/name;directory.mkdir(exist_ok=True)
        if not (directory/'keyframes.csv').exists():
            subprocess.run([str(binary),str(folder/'Map.osa'),str(root/'Vocabulary/ORBvoc.txt'),'-1','1','0','',str(directory)],check=True)
        frames[name]=np.atleast_1d(np.genfromtxt(directory/'keyframes.csv',delimiter=',',names=True))
        for file in ['points.csv','observations.csv']:
            (directory/file).unlink(missing_ok=True)
        histories[name]=initialization_history(folder)
    bag_path=Path(comparison['bag']);settings=source/'monitor_stereo/replay_settings.yaml'
    cache=output/'original_imu.npz'
    if cache.exists():
        with np.load(cache) as stored:
            stamps=stored['stamps'];omega=stored['omega'];acceleration=stored['acceleration']
    else:
        from rclpy.serialization import deserialize_message
        from sensor_msgs.msg import Imu
        bag=Bag(bag_path,settings);stamps=[];omega=[];acceleration=[]
        try:
            for stamp,reference in bag.imu:
                message=deserialize_message(bag.read(reference),Imu)
                stamps.append(stamp)
                omega.append([message.angular_velocity.x,message.angular_velocity.y,message.angular_velocity.z])
                acceleration.append([message.linear_acceleration.x,message.linear_acceleration.y,message.linear_acceleration.z])
        finally:bag.close()
        stamps=np.array(stamps,dtype=np.int64);omega=np.array(omega);acceleration=np.array(acceleration)
        np.savez_compressed(cache,stamps=stamps,omega=omega,acceleration=acceleration)
    rotations={};plots={}
    for name,table in frames.items():
        print('Rotation consistency:',name,flush=True)
        result,plot=rotation_audit(table,source/name/'replay_settings.yaml',histories[name]['health_origin_s'],stamps,omega)
        rotations[name]=result;plots[name]=plot
        print(json.dumps({k:result.get(k) for k in ['raw_heldout_error_deg','bias_fit_heldout_error_deg','native_final_bias_heldout_error_deg','effective_constant_bias_fit_rad_s','rotation_excitation_ratios']},indent=2),flush=True)
    report={'comparison':str(source),'bag':str(bag_path),'initialization':histories,'rotation_consistency':rotations,
            'imu_samples':len(stamps),'max_imu_gap_ms':float(np.diff(stamps).max()/1e6),
            'loop_thresholds_changed':False,'settings_changed':False,
            'current_loop_source_matches_experiment':sha256(root/'src/LoopClosing.cc')==json.loads((source/'ExperimentInput.json').read_text())['loop_closing_source_sha256'],
            'interpretation_limit':'This audit measures consistency of final saved maps. Causal attribution to initialization needs time-resolved initialization/bias/residual telemetry or controlled start-window replays.'}
    (output/'audit.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    os.environ.setdefault('MPLCONFIGDIR','/tmp/decxin_mpl_config')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(14,8),sharey=True)
    for axis,(name,plot) in zip(axes.flat,plots.items()):
        if plot:
            axis.plot(plot['time_s'],plot['raw_error_deg'],'.',ms=3,label='Raw gyro')
            axis.plot(plot['time_s'],plot['fitted_bias_error_deg'],'.',ms=3,label='Effective bias fit (diagnostic)')
            if plot['native_bias_error_deg'] is not None:
                axis.plot(plot['time_s'],plot['native_bias_error_deg'],'.',ms=3,label='Saved median SLAM gyro bias')
        axis.set_title(name);axis.set_xlabel('Recorded time (s)');axis.set_ylabel('Relative rotation disagreement (deg)')
        axis.set_ylim(0,5);axis.grid(alpha=.3);axis.legend(fontsize=8)
    fig.suptitle('Visual keyframe rotations versus gyro integration over ~0.5s intervals; no ground truth\nTraining/heldout diagnostic fits do not establish a replacement calibration')
    fig.tight_layout();fig.savefig(output/'rotation_consistency.png',dpi=140)
    print('Audit:',output/'audit.json',flush=True)


if __name__=='__main__':main()
