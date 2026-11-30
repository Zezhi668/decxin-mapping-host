"""Reference-matched ENU telemetry and ordered recorded-waypoint playback."""
import bisect
import math
import numpy as np


class DemoState:
    def __init__(self,route,T,identity,frame,shift_ns,frame_revision=0):
        self.route,self.T,self.identity,self.frame,self.shift_ns=route,np.array(T),identity,frame,shift_ns
        self.reference_map_id,self.reference_init_id=[int(v) for v in identity.rsplit(':',2)[1:]]
        self.frame_revision=frame_revision
        self.points=route['waypoints'];self.stamps=[p['stamp_ns'] for p in self.points]
        self.status=None;self.status_received=-math.inf;self.pose_received=-math.inf
        self.sensor=np.zeros(3);self.velocity=np.zeros(3);self.pose_stamp=None;self.quaternion=None
        self.index=0;self.ack_stamp=None;self.accepted=0;self.rejected=0;self.observed_indices=set()
        self.camera_path=[];self.camera_path_stamps=[]
        self.task=self.transform(self.points[-1]['position_native_m'])
        f=self.T[:3,:3]@np.array(self.points[-1]['camera_forward_native'])
        self.task_yaw=float(np.arctan2(f[1],f[0]))
    def transform(self,p):return self.T[:3,:3]@np.array(p)+self.T[:3,3]
    def ingest_status(self,value,now):
        if (value.get('reference_atlas_sha256')!=self.identity.split(':')[0]
                or value.get('reference_map_id')!=self.reference_map_id
                or value.get('reference_init_kf_id')!=self.reference_init_id):
            self.status=None;return
        self.status,self.status_received=value,now
    def ingest_pose(self,frame,stamp,p,q,now):
        s=self.status or {}
        if (frame!=self.route['native_frame'] or not s.get('reference_aligned')
                or not s.get('tracking_ok') or not s.get('pose_observed') or now-self.status_received>1.):return False
        point=self.transform(p);q=np.array(q,dtype=float)
        if not np.isfinite(point).all() or not np.isfinite(q).all() or abs(np.linalg.norm(q)-1)>1e-3:return False
        dt=(stamp-self.pose_stamp)*1e-9 if self.pose_stamp is not None else None
        if dt is not None and dt<=0:return False
        d=np.linalg.norm(point-self.sensor)
        if dt is not None and dt<=1. and (d>1. or d/dt>8.):self.rejected+=1;return False
        self.velocity=(point-self.sensor)/dt if dt is not None and dt<=1. else np.zeros(3)
        self.sensor=point;self.pose_stamp=stamp;self.quaternion=q.tolist();self.pose_received=now;self.accepted+=1
        self.camera_path.append([float(v) for v in p]);self.camera_path_stamps.append(stamp)
        return True
    def acknowledge(self,raw_stamp):
        stamp=raw_stamp+self.shift_ns
        origin=self.route['recording_first_exposure_stamp_ns']
        if stamp<origin or stamp>origin+int((self.route['trim']['requested_end_s']+2)*1e9):return
        if self.ack_stamp is not None and stamp<=self.ack_stamp:return
        self.ack_stamp=stamp
        self.index=min(bisect.bisect_left(self.stamps,stamp),self.index+1,len(self.points)-1)
        if stamp>=self.stamps[0]:self.observed_indices.add(self.index)
    def snapshot(self,now,running=True):
        s=self.status or {}
        healthy=bool(running and self.pose_stamp is not None and now-self.pose_received<=1.
            and now-self.status_received<=1. and s.get('tracking_ok') and s.get('pose_observed') and s.get('reference_aligned'))
        target=self.points[self.index];trajectory=self.transform(target['position_native_m'])
        return dict(map_id=self.identity,frame_revision=self.frame_revision,running=running,trajectory_index=self.index,waypoint_count=len(self.points),
            trajectory_position_enu_m=trajectory.tolist(),trajectory_position_native_m=target['position_native_m'],
            task_position_enu_m=self.task.tolist(),task_position_native_m=self.points[-1]['position_native_m'],task_yaw_enu_rad=self.task_yaw,
            sensor_position_enu_m=self.sensor.tolist(),sensor_velocity_enu_mps=self.velocity.tolist() if healthy else [0.,0.,0.],
            robot_trajectory_position_enu_m=trajectory.tolist() if healthy else self.sensor.tolist(),
            trajectory_velocity_enu_mps=[0.,0.,0.],self_check_status=int(healthy),pose_source_stamp_ns=self.pose_stamp,
            camera_position_native_m=None if self.pose_stamp is None else (self.T[:3,:3].T@(self.sensor-self.T[:3,3])).tolist(),
            camera_quaternion_native_xyzw=self.quaternion,processed_stamp_ns=self.ack_stamp,accepted_reference_poses=self.accepted,
            camera_path_native_m=self.camera_path,camera_path_stamp_ns=self.camera_path_stamps,
            completed=bool(self.ack_stamp is not None and self.ack_stamp>=self.stamps[-1] and self.index==len(self.points)-1),
            progress_mode='Recorded sensor-time waypoint schedule; localization is independently measured by reference PnP',
            frame_id=self.frame,heartbeat_monotonic=now,vehicle_commands_enabled=False)
