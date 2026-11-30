#!/usr/bin/env python3
"""Extract a map-bound, trimmed camera-center demonstration route from saved poses."""
import argparse
import csv
from decimal import Decimal
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def segment_error(points):
    delta = points[-1]-points[0]
    length2 = float(delta@delta)
    u = np.clip((points-points[0])@delta/max(length2, 1e-16), 0, 1)
    return np.linalg.norm(points-(points[0]+u[:, None]*delta), axis=1).max()


def select_points(positions, forward, max_segment, tolerance, max_heading):
    """Keep original poses in time order; bound every shortcut and heading change."""
    yaw = np.unwrap(np.arctan2(forward[:, 1], forward[:, 0]))
    kept = [0]
    while kept[-1] < len(positions)-1:
        i = kept[-1]
        last = i+1
        if np.linalg.norm(positions[last]-positions[i]) > max_segment+1e-8:
            raise ValueError('Original pose gap exceeds maximum route segment; inspect source')
        for j in range(i+2, len(positions)):
            if (np.linalg.norm(positions[j]-positions[i]) > max_segment
                    or segment_error(positions[i:j+1]) > tolerance
                    or np.max(np.abs(yaw[i:j+1]-yaw[i])) > max_heading):
                break
            last = j
        kept.append(last)
    return kept


def extract(bundle, output, scene, origin_ns, start, end, max_segment=2., tolerance=.15, max_heading_degrees=45.):
    bundle, output = Path(bundle).resolve(), Path(output).resolve()
    if output.exists() or not 0 <= start < end or not 0 < tolerance < max_segment:
        raise ValueError('Require new output directory and valid trim/sampling limits')
    manifest = json.loads((bundle/'reference_bundle.json').read_text())
    trajectory = bundle/'poses/keyframes.txt'
    if sha(trajectory) != manifest['artifacts']['poses/keyframes.txt']['sha256']:
        raise ValueError('Reference camera poses changed')
    rows = [line.split() for line in trajectory.read_text().splitlines() if line.strip()]
    stamps = np.array([int(Decimal(r[0])*10**9) for r in rows], dtype=np.int64)
    if np.any(np.diff(stamps) <= 0):
        raise ValueError('Reference poses must be strictly ordered')
    times = (stamps-int(origin_ns))*1e-9
    indices = np.flatnonzero((times >= start)&(times <= end))
    if len(indices) < 3:
        raise ValueError('Too few retained camera poses')
    values = np.array([[float(v) for v in rows[i][1:]] for i in indices])
    positions, quaternions = values[:, :3], values[:, 3:]
    forward = Rotation.from_quat(quaternions).as_matrix()[:, :, 2]
    if not np.isfinite(values).all() or np.any(np.linalg.norm(forward[:, :2], axis=1) < .25):
        raise ValueError('Invalid or near-vertical camera pose remains after trimming')
    selected = select_points(positions, forward, max_segment, tolerance, math.radians(max_heading_degrees))
    if len(selected) > 128:
        raise ValueError(f'{len(selected)} waypoints exceed mission capacity; choose a larger segment limit')
    origin = positions[0]
    north = forward[0].copy();north[2]=0;north/=np.linalg.norm(north)
    R_local = np.stack([np.cross(north,[0.,0.,1.]),north,[0.,0.,1.]])
    T_local = np.eye(4);T_local[:3,:3]=R_local;T_local[:3,3]=-R_local@origin
    waypoints = []
    for n, j in enumerate(selected):
        source = int(indices[j])
        local = R_local@(positions[j]-origin)
        local_forward = R_local@forward[j]
        waypoints.append(dict(id=n, stamp_ns=int(stamps[source]), seconds_from_recording_start=float(times[source]),
            source_keyframe_index=source, position_native_m=positions[j].tolist(),
            position_demo_enu_m=local.tolist(),position_demo_neu_m=local[[1,0,2]].tolist(),
            yaw_demo_enu_rad=float(np.arctan2(local_forward[1],local_forward[0])),
            quaternion_native_xyzw=quaternions[j].tolist(), camera_forward_native=forward[j].tolist(),
            acceptance_radius_m=.3))
    errors = [float(segment_error(positions[i:j+1])) for i,j in zip(selected,selected[1:])]
    route = dict(version=1, scene=scene, atlas_sha256=manifest['bundle_id'],
        dense_ply_sha256=manifest['artifacts']['gaussian/point_cloud.ply']['sha256'],
        native_frame=manifest['native_frame'], pose_convention=manifest['pose_convention'], units='metres',
        recording_first_exposure_stamp_ns=int(origin_ns), source_trajectory_sha256=sha(trajectory),
        trim=dict(requested_start_s=start, requested_end_s=end, retained_start_s=waypoints[0]['seconds_from_recording_start'],
                  retained_end_s=waypoints[-1]['seconds_from_recording_start'],
                  reason='Remove beginning handling and the lowering/ground/ceiling-view ending; boundaries selected from recorded views and camera poses'),
        sampling=dict(maximum_segment_m=max_segment, maximum_source_path_deviation_m=tolerance,
                      heading_change_trigger_degrees=max_heading_degrees, original_keyframe_poses_only=True,
                      measured_maximum_path_deviation_m=max(errors),
                      measured_maximum_segment_m=float(np.linalg.norm(np.diff(positions[selected],axis=0),axis=1).max()),
                      maximum_source_keyframe_gap_s=float(np.diff(stamps[indices]).max()*1e-9)),
        retained_camera_poses=len(indices), waypoint_count=len(waypoints),
        recorded_path_length_m=float(np.linalg.norm(np.diff(positions,axis=0),axis=1).sum()),
        waypoint_path_length_m=float(np.linalg.norm(np.diff(positions[selected],axis=0),axis=1).sum()),
        suggested_local_frame=dict(origin_native_m=origin.tolist(), north_point_native_m=(origin+north).tolist(),
             up_native=[0.,0.,1.],T_local_native_map=T_local.tolist(), definition='Demo convention: first retained camera center is origin; its horizontal viewing direction is local North. Not geographic North.'),
        waypoints=waypoints, automatic_vehicle_commands=False,
        scope='Camera-center route reproduced from a held-UAV recording; no body-size offset, landing or takeoff segments added')
    output.mkdir(parents=True)
    (output/'route.json').write_text(json.dumps(route,indent=2,allow_nan=False)+'\n')
    with (output/'waypoints.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['id','stamp_ns','seconds_from_recording_start','x_m','y_m','z_m','qx','qy','qz','qw','acceptance_radius_m'])
        for item in waypoints:
            w.writerow([item['id'],item['stamp_ns'],item['seconds_from_recording_start'],*item['position_native_m'],*item['quaternion_native_xyzw'],item['acceptance_radius_m']])
    (output/'trimmed_camera_poses.tum').write_text(''.join(' '.join(rows[i])+'\n' for i in indices))
    with (output/'waypoints_enu.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['id','seconds_from_recording_start','east_m','north_m','up_m','yaw_enu_rad'])
        for item in waypoints:
            w.writerow([item['id'],item['seconds_from_recording_start'],*item['position_demo_enu_m'],item['yaw_demo_enu_rad']])
    artifact_names=('route.json','waypoints.csv','waypoints_enu.csv','trimmed_camera_poses.tum')
    (output/'RouteManifest.json').write_text(json.dumps(dict(scene=scene,atlas_sha256=route['atlas_sha256'],
        dense_ply_sha256=route['dense_ply_sha256'],artifacts={n:sha(output/n) for n in artifact_names}),indent=2)+'\n')
    print(json.dumps({k:route[k] for k in ('scene','trim','retained_camera_poses','waypoint_count','recorded_path_length_m','waypoint_path_length_m','sampling')},indent=2))
    return route


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('bundle',type=Path);p.add_argument('output',type=Path);p.add_argument('--scene',required=True)
    p.add_argument('--recording-origin-ns',type=int,required=True);p.add_argument('--start',type=float,required=True);p.add_argument('--end',type=float,required=True)
    p.add_argument('--max-segment',type=float,default=2.);p.add_argument('--tolerance',type=float,default=.15)
    a=p.parse_args();extract(a.bundle,a.output,a.scene,a.recording_origin_ns,a.start,a.end,a.max_segment,a.tolerance)
