#!/usr/bin/env python3
"""Run the DECXIN stereo / stereo-IMU x monitor / earlier calibration comparison."""
import argparse
import csv
import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from zoneinfo import ZoneInfo

import numpy as np

from configure_decxin_calibration import generate
from review_tracking_health import review

WORKSPACE = Path(__file__).resolve().parents[1]
BAG = Path('/home/gkk/decxin_bag_20261009_072629_4010')
RUNS = [('monitor_stereo', 'monitor', 'stereo'),
        ('monitor_stereo_imu', 'monitor', 'stereo-imu'),
        ('earlier_stereo', 'earlier', 'stereo'),
        ('earlier_stereo_imu', 'earlier', 'stereo-imu')]


def tracked_keyframes(folder, poses):
    rows=list(csv.DictReader((folder/'TrackingHealth.csv').open()))
    stamps=np.array([float(r['timestamp']) for r in rows])
    right=np.clip(np.searchsorted(stamps,poses[:,0]),0,len(stamps)-1)
    left=np.maximum(right-1,0)
    closest=np.where(np.abs(stamps[left]-poses[:,0])<np.abs(stamps[right]-poses[:,0]),left,right)
    return np.array([abs(stamps[i]-t)<.000004 and rows[i]['state']=='2' and rows[i]['reset_pending']=='0'
                     for i,t in zip(closest,poses[:,0])])


def summarize_run(folder):
    health = folder/'TrackingHealth.csv'
    result = review(health)
    manifest = json.loads((folder/'PlaybackInput.json').read_text())
    text = (folder/'runtime.log').read_text()
    result.update(mode=manifest['sensor_mode'], settings_source=manifest['settings_source'],
                  playback_complete=manifest.get('playback_complete', False),
                  acknowledged_frames=manifest.get('processed_frame_acknowledgements', 0),
                  selected_frames=manifest['selected_stereo_pairs'],
                  selected_raw_stamp_sha256=manifest['selected_raw_stamp_sha256'],
                  processed_raw_stamp_sha256=manifest.get('processed_raw_stamp_sha256'),
                  loop_detections=text.count('*Loop detected'), loop_rejections=text.count('BAD LOOP!!!'),
                  loop_corrections_inferred=text.count('*Loop detected')-text.count('BAD LOOP!!!'),
                  low_motion_resets=text.count('Not enough motion for initializing.'),
                  active_map_reset_completions=text.count('LM: Active map reset, Done!!!'),
                  visual_failure_early_imu_resets=text.count('IMU is not or recently initialized.'),
                  new_maps=text.count('New Map created with'), atlas_bytes=(folder/'Map.osa').stat().st_size,
                  result_directory=str(folder))
    rows = list(csv.DictReader(health.open()))
    rotations = []
    for match in re.findall(r'^phi = (.+)$', text, re.M):
        try:
            values = [float(v) for v in match.split()[:3]]
            if len(values) == 3: rotations.append(values)
        except ValueError:
            pass
    if rotations:
        phi = np.abs(np.array(rotations))
        gates = np.array([.008, .008, .349])
        result['loop_rotation_check'] = {
            'logged_corrections':len(phi),
            'absolute_components_deg_min_median_max':np.degrees(
                np.array([phi.min(axis=0),np.median(phi,axis=0),phi.max(axis=0)])).tolist(),
            'gate_components_deg':np.degrees(gates).tolist(),
            'gate_failures_per_axis':np.sum(phi>=gates,axis=0).tolist()}
    origin = float(rows[0]['timestamp'])
    timings = np.array([float(r['tracking_ms']) for r in rows])
    result['tracking_time_ms'] = {'median':float(np.median(timings)),
                                  'p95':float(np.percentile(timings,95)), 'max':float(timings.max())}
    interruptions, current = [], []
    for row in rows:
        if row['state'] != '2' or row['reset_pending'] == '1':
            current.append(row)
        elif current:
            interruptions.append(current);current=[]
    if current: interruptions.append(current)
    result['non_ok_intervals'] = [
        {'start_s':float(group[0]['timestamp'])-origin,
         'end_s':float(group[-1]['timestamp'])-origin,
         'states':sorted({int(r['state']) for r in group}),
         'ba2_observed_in_interval':any(r['imu_ba2']=='1' for r in group)}
        for group in interruptions if float(group[-1]['timestamp'])-float(group[0]['timestamp'])>.3]
    illuminated = [r for r in rows if 10 <= float(r['timestamp'])-origin <= 213]
    result['tracking_ok_fraction_10_to_213s'] = sum(int(r['state']) == 2 and r['reset_pending'] == '0' for r in illuminated)/len(illuminated) if illuminated else None
    result['first_imu_refinement_seconds'] = {}
    for field in ('imu_initialized', 'imu_ba1', 'imu_ba2'):
        first = next((r for r in rows if r[field] == '1'), None)
        result['first_imu_refinement_seconds'][field] = float(first['timestamp'])-origin if first else None
    trajectory = folder/'CameraTrajectory.txt'
    if trajectory.exists() and trajectory.stat().st_size:
        poses = np.loadtxt(trajectory, ndmin=2)
        result['saved_trajectory_time_span_s'] = float(poses[-1,0]-poses[0,0])
        result['saved_trajectory_start_s'] = float(poses[0,0]-origin)
        result['saved_trajectory_end_s'] = float(poses[-1,0]-origin)
        result['saved_trajectory_endpoint_separation_m'] = float(np.linalg.norm(poses[-1,1:4]-poses[0,1:4]))
        result['endpoint_separation_is_ground_truth_error'] = False
    keyframes = folder/'KeyFrameTrajectory.txt'
    if keyframes.exists() and keyframes.stat().st_size:
        poses = np.loadtxt(keyframes, ndmin=2)
        result['optimized_keyframe_poses'] = len(poses)
        result['optimized_keyframe_span_s'] = float(poses[-1,0]-poses[0,0])
        result['optimized_keyframe_extent_m'] = float(np.linalg.norm(np.ptp(poses[:,1:4],axis=0)))
        good=tracked_keyframes(folder,poses)
        result['keyframes_captured_while_tracking_ok']=int(good.sum())
        result['keyframes_captured_without_ok_tracking']=int((~good).sum())
        if good.any():result['tracked_keyframe_extent_m']=float(np.linalg.norm(np.ptp(poses[good,1:4],axis=0)))
    return result


def report(output):
    results = {}
    for name, _, _ in RUNS:
        folder = output/name
        if (folder/'TrackingSummary.json').exists() and (folder/'Map.osa').exists():
            results[name] = summarize_run(folder)
    summary = {'bag':str(BAG), 'runs':results, 'ground_truth_available':False,
               'loop_rejection_limits_changed':False,
               'method':'Sequential full-bag runs, fresh atlases, identical raw image timestamps and 15Hz selection, original IMU data, lockstep acknowledgements, half-speed default playback. Earlier supplied stereo and Kalibr reports are reconstructed without changing active calibration.',
               'caveats':['One run per combination; threaded SLAM can vary between runs.',
                          'An endpoint distance is not a closure error unless both times depict the same physical pose.',
                          'Stereo-only and stereo-IMU have different native loop acceptance policies.',
                          'Both trajectory files select the largest surviving map, not stitched independent maps.',
                          'Per-frame native lost-history flags can omit older poses after later resets. Plots use final optimized keyframe poses.',
                          'trajectories.png uses keyframes captured with state OK and no pending reset, projected onto each path\'s principal plane. all_keyframes.png includes uncertain keyframes created while tracking was lost. These plots do not establish ground-truth accuracy.']}
    digests={r.get('processed_raw_stamp_sha256') for r in results.values()}
    summary['identical_processed_images_verified']=(len(results)==4 and len(digests)==1 and None not in digests and
        all(r['playback_complete'] and r['frames']==r['selected_frames']==r['acknowledged_frames'] for r in results.values()))
    summary['failed_runs']=[name for name,_,_ in RUNS if (output/f'{name}_exit.json').exists() and
                            json.loads((output/f'{name}_exit.json').read_text())['exit_status']]
    (output/'comparison.json').write_text(json.dumps(summary,indent=2)+'\n')
    columns = ['run','ok_fraction','tracking_ok_fraction_10_to_213s','map_initializations','low_motion_resets',
               'longest_same_map_tracking_s','loop_detections','loop_rejections','loop_corrections_inferred',
               'optimized_keyframe_poses','optimized_keyframe_span_s','optimized_keyframe_extent_m','atlas_bytes']
    with (output/'comparison.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=columns);writer.writeheader()
        for name,r in results.items():writer.writerow({'run':name,**{k:r.get(k) for k in columns[1:]}})
    if results:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from matplotlib.colors import Normalize
        fig=plt.figure(figsize=(14,10),constrained_layout=True)
        for i,(name,_,_) in enumerate(RUNS):
            ax=fig.add_subplot(2,2,i+1,projection='3d')
            path=output/name/'KeyFrameTrajectory.txt'
            if path.exists() and path.stat().st_size:
                poses=np.loadtxt(path,ndmin=2); xyz=poses[:,1:4]
                # Independent map frames: preserve metric geometry, no trajectory fitting.
                ax.plot(*xyz.T,linewidth=.6,color='0.6')
                ax.scatter(*xyz.T,c=poses[:,0]-poses[0,0],s=2,cmap='viridis')
                ax.scatter(*xyz[0],color='green',s=40,label='start')
                ax.scatter(*xyz[-1],color='red',s=40,label='end')
                mid=(xyz.max(axis=0)+xyz.min(axis=0))/2
                radius=max(float(np.ptp(xyz,axis=0).max()/2),.1)
                ax.set_xlim(mid[0]-radius,mid[0]+radius);ax.set_ylim(mid[1]-radius,mid[1]+radius);ax.set_zlim(mid[2]-radius,mid[2]+radius)
                ax.set_box_aspect((1,1,1));ax.legend()
            ax.set_title(name.replace('_',' '));ax.set_xlabel('X (m)');ax.set_ylabel('Y (m)');ax.set_zlabel('Z (m)')
        fig.suptitle('All optimized keyframes, including after tracking loss; independent map frames; no ground truth')
        fig.savefig(output/'all_keyframes.png',dpi=160);plt.close(fig)
        fig,axes=plt.subplots(2,2,figsize=(12,10),constrained_layout=True)
        projected=[]
        for ax,(name,_,_) in zip(axes.flat,RUNS):
            path=output/name/'KeyFrameTrajectory.txt'
            if path.exists() and path.stat().st_size:
                poses=np.loadtxt(path,ndmin=2)
                poses=poses[tracked_keyframes(output/name,poses)]
                if len(poses)>1:
                    xyz=poses[:,1:4];center=xyz.mean(axis=0)
                    _,_,basis=np.linalg.svd(xyz-center,full_matrices=False)
                    plane=(xyz-center)@basis[:2].T
                    start_time=float(next(csv.DictReader((output/name/'TrackingHealth.csv').open()))['timestamp'])
                    ax.plot(*plane.T,color='0.7',linewidth=.6)
                    ax.scatter(*plane.T,c=poses[:,0]-start_time,s=8,cmap='viridis',vmin=0,vmax=288)
                    ax.scatter(*plane[0],color='green',s=40,label='first OK keyframe')
                    ax.scatter(*plane[-1],color='red',s=40,label='last OK keyframe')
                    ax.legend(fontsize=8);projected.append((ax,plane))
            ax.set_title(name.replace('_',' '));ax.set_xlabel('Principal plane u (m)');ax.set_ylabel('Principal plane v (m)');ax.set_aspect('equal');ax.grid(alpha=.2)
        if projected:
            radius=max(np.ptp(plane,axis=0).max() for _,plane in projected)*.56
            for ax,plane in projected:
                center=(plane.max(axis=0)+plane.min(axis=0))/2
                ax.set_xlim(center[0]-radius,center[0]+radius);ax.set_ylim(center[1]-radius,center[1]+radius)
        fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(0,288),cmap='viridis'),
                     ax=list(axes.flat),shrink=.8,label='Recorded seconds from first processed image')
        fig.suptitle('Optimized keyframes captured while tracking OK; independent principal planes, equal metre scales\nColours progress from purple to yellow in recorded time; no ground truth')
        fig.savefig(output/'trajectories.png',dpi=160);plt.close(fig)
        fig,axes=plt.subplots(4,1,figsize=(14,10),sharex=True,constrained_layout=True)
        for ax,(name,_,_) in zip(axes,RUNS):
            path=output/name/'TrackingHealth.csv'
            if path.exists():
                rows=list(csv.DictReader(path.open()))
                if rows:
                    stamps=np.array([float(r['timestamp']) for r in rows]);stamps-=stamps[0]
                    ax.step(stamps,[int(r['state']) for r in rows],where='post',label='tracking state')
                    if results.get(name,{}).get('mode')=='stereo-imu':
                        ax.plot(stamps,[int(r['imu_ba2']) for r in rows],label='IMU BA2')
            ax.set_yticks([0,1,2,3,4],['no images','initializing','OK','recently lost','lost']);ax.set_title(name);ax.grid(alpha=.2);ax.legend(loc='upper right')
        axes[-1].set_xlabel('Recorded seconds from first tracked frame')
        fig.savefig(output/'tracking_states.png',dpi=160);plt.close(fig)
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--rate',type=float,default=.5)
    parser.add_argument('--max-fps',type=float,default=15.)
    parser.add_argument('--domain-id',type=int,default=94)
    parser.add_argument('--report-only',type=Path,help='Rebuild summaries/plots from an existing comparison')
    args=parser.parse_args()
    if args.report_only:
        report(args.report_only.resolve());return
    if not np.isfinite(args.rate) or args.rate<=0 or not np.isfinite(args.max_fps) or args.max_fps<=0:
        parser.error('rate and max-fps must be positive finite numbers')
    stamp=datetime.datetime.now(ZoneInfo('America/Los_Angeles')).strftime('%Y%m%d_%H%M%S')
    output=(args.output or Path(f'/home/gkk/decxin_comparison_072629_{stamp}_{os.getpid()}')).expanduser().resolve()
    output.mkdir(parents=True,exist_ok=False)
    cal=output/'calibrations';cal.mkdir()
    monitor=cal/'monitor.yaml';earlier=cal/'earlier.yaml'
    shutil.copyfile(BAG/'decxin/decxin_slam.yaml',monitor)
    sources=WORKSPACE/'src/orbslam3_decxin/config/calibration_sources'
    earlier.write_text(generate(sources/'stereo.txt',sources/'imucam.txt',304.))
    provenance={'bag':str(BAG),'monitor_source':str(BAG/'decxin/decxin_slam.yaml'),
                'earlier_sources':[str(sources/'stereo.txt'),str(sources/'imucam.txt')],
                'settings_sha256':{p.stem:hashlib.sha256(p.read_bytes()).hexdigest() for p in (monitor,earlier)}}
    orb_root=Path(os.environ.get('ORB_SLAM3_ROOT','/home/gkk/ORB_SLAM3'))
    provenance['loop_closing_source_sha256']=hashlib.sha256((orb_root/'src/LoopClosing.cc').read_bytes()).hexdigest()
    provenance['loop_rejection_limits_changed']=False
    (output/'ExperimentInput.json').write_text(json.dumps(provenance,indent=2)+'\n')
    print(f'Comparison results: {output}',flush=True)
    launcher=Path.home()/'test_slam_decxin_bag.sh'
    failures=[]
    for name,calibration,mode in RUNS:
        print(f'Starting {name}',flush=True)
        command=['bash',str(launcher),str(BAG),'--settings',str(cal/f'{calibration}.yaml'),
                 '--sensor-mode',mode,'--lockstep','--headless','--rate',str(args.rate),
                 '--max-fps',str(args.max_fps),'--domain-id',str(args.domain_id),'--output',str(output/name)]
        with (output/f'{name}_player.log').open('w') as log:
            result=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT)
        (output/f'{name}_exit.json').write_text(json.dumps({'command':command,'exit_status':result.returncode},indent=2)+'\n')
        if result.returncode:
            failures.append(name);print(f'FAILED {name}; see {output/name}/runtime.log and player log',flush=True)
        else:
            summary=summarize_run(output/name)
            print(json.dumps({'run':name,**{k:summary[k] for k in ('frames','ok_fraction','map_initializations','loop_detections','loop_rejections')}}),flush=True)
    summary=report(output)
    digests={r.get('processed_raw_stamp_sha256') for r in summary['runs'].values()}
    valid=(len(summary['runs'])==4 and len(digests)==1 and None not in digests and
           all(r['playback_complete'] and r['frames']==r['selected_frames']==r['acknowledged_frames'] for r in summary['runs'].values()))
    summary['identical_processed_images_verified']=valid
    summary['failed_runs']=failures
    (output/'comparison.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(f'Comparison complete: {output}/comparison.csv\nTrajectory plots: {output}/trajectories.png',flush=True)
    if failures or not valid:raise SystemExit('One or more experiments failed or processed different frames; inspect comparison.json')


if __name__=='__main__':main()
