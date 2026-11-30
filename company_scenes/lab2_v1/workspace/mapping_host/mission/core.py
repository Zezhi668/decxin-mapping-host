"""Persistent, versioned waypoint state. Positions use metres, rotations use ENU.

This module issues no vehicle commands. A waypoint is usable only with a manually
defined frame and fresh, reference-matched localization. Freshness uses the OPi's
monotonic receive clock, never the RTX host's wall clock.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import threading
import time

import numpy as np


class Conflict(ValueError):
    pass


def xyz(value):
    v = np.asarray(value, dtype=float)
    if v.shape != (3,) or not np.isfinite(v).all() or np.max(np.abs(v)) > 10000:
        raise ValueError('Expected three finite coordinates in metres, within 10 km')
    return v


def manual_frame(origin, north_point, up):
    origin, north, up = xyz(origin), xyz(north_point), xyz(up)
    if np.linalg.norm(up) < 1e-6:
        raise ValueError('Up vector must be nonzero')
    up = up / np.linalg.norm(up)
    north = north-origin
    north -= up*np.dot(north, up)
    if np.linalg.norm(north) < .1:
        raise ValueError('North point must be at least 10 cm from origin horizontally')
    north /= np.linalg.norm(north)
    R = np.stack([np.cross(north, up), north, up])
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, -R @ origin
    return T


def rigid(value):
    T = np.asarray(value, dtype=float)
    if T.shape != (4, 4) or not np.isfinite(T).all():
        raise ValueError('Expected finite 4 by 4 rigid transform')
    if (not np.allclose(T[3], [0, 0, 0, 1], atol=1e-8)
            or not np.allclose(T[:3, :3] @ T[:3, :3].T, np.eye(3), atol=1e-6)
            or abs(np.linalg.det(T[:3, :3])-1) > 1e-6):
        raise ValueError('Frame must be a right-handed rigid transform with unit scale')
    return T


class Mission:
    def __init__(self, bundle, directory, *, timeout=1.0, clock=time.monotonic):
        self.bundle = bundle
        self.map_id = f"{bundle['bundle_id']}:{bundle['map_id']}:{bundle['init_kf_id']}"
        self.native_frame = bundle['native_frame']
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.path = self.directory/'mission.json'
        self.lock, self.clock, self.timeout = threading.RLock(), clock, timeout
        self.pose = self.status = None
        self.pose_received = self.status_received = -math.inf
        self.alignment_revision = None
        self.suspect_jump = False
        self.state = dict(version=1, map_id=self.map_id, revision=0, frame_revision=0,
                          local_frame=None, waypoints=[], next_index=0, active=False)
        if self.path.exists():
            old = json.loads(self.path.read_text())
            if old['map_id'] != self.map_id:
                raise ValueError('Mission directory belongs to a different reference map')
            if old.get('local_frame'):
                rigid(old['local_frame']['T_local_native_map'])
            self.state = old
            # Restart never resumes a mission without operator selection.
            self.state['active'] = False
            self.state['revision'] += 1
            self._save()

    def _save(self):
        temp = self.path.with_suffix('.json.tmp')
        with temp.open('w') as f:
            json.dump(self.state, f, indent=2, allow_nan=False)
            f.write('\n')
            f.flush()
            os.fsync(f.fileno())
        temp.replace(self.path)

    def _healthy(self):
        s = self.status or {}
        return (self.pose is not None and not self.suspect_jump
                and self.clock()-self.pose_received <= self.timeout
                and self.clock()-self.status_received <= self.timeout
                and s.get('tracking_ok') is True and s.get('pose_observed') is True
                and s.get('reference_aligned') is True
                and s.get('reference_atlas_sha256') == self.bundle['bundle_id']
                and s.get('reference_map_id') == self.bundle['map_id']
                and s.get('reference_init_kf_id') == self.bundle['init_kf_id'])

    def ingest_status(self, status):
        with self.lock:
            revision = (status.get('reference_atlas_sha256'), status.get('reference_map_id'),
                        status.get('reference_init_kf_id'), status.get('map_id'), status.get('init_kf_id'),
                        status.get('reference_frame_revision'))
            changed = self.alignment_revision is not None and revision != self.alignment_revision
            self.status, self.status_received = dict(status), self.clock()
            self.alignment_revision = revision
            if changed:
                self.pose = None
                self.suspect_jump = False
            if self.state['active'] and (changed or not self._healthy()):
                self.state['active'] = False
                self.state['revision'] += 1
                self._save()

    def ingest_pose(self, *, frame, stamp_ns, position, quaternion_xyzw):
        p, q = xyz(position), np.asarray(quaternion_xyzw, dtype=float)
        if frame != self.native_frame or q.shape != (4,) or not np.isfinite(q).all() or abs(np.linalg.norm(q)-1) > 1e-3:
            raise ValueError('Pose must have matching reference frame and unit quaternion')
        if not isinstance(stamp_ns, int) or stamp_ns < 0:
            raise ValueError('Invalid sensor timestamp')
        with self.lock:
            if self.pose:
                dt = (stamp_ns-self.pose['stamp_ns'])*1e-9
                if dt <= 0:
                    raise ValueError('Pose timestamps must increase')
                distance = np.linalg.norm(p-np.asarray(self.pose['position_native_m']))
                if dt <= self.timeout and (distance > 1.0 or distance/dt > 8.0):
                    self.suspect_jump = True
                    if self.state['active']:
                        self.state['active'] = False
                        self.state['revision'] += 1
                        self._save()
                    raise ValueError('Reference pose jump; mission paused until localization recovers')
            self.suspect_jump = False
            self.pose = dict(frame_id=frame, stamp_ns=stamp_ns, position_native_m=p.tolist(),
                             quaternion_native_xyzw=q.tolist())
            self.pose_received = self.clock()

    def snapshot(self):
        with self.lock:
            result = json.loads(json.dumps(self.state))
            healthy = self._healthy()
            # A dropout must not silently resume when tracking returns.
            if result['active'] and not healthy:
                self.state['active'] = result['active'] = False
                self.state['revision'] += 1
                result['revision'] = self.state['revision']
                self._save()
            frame = result['local_frame']
            T = rigid(frame['T_local_native_map']) if frame else None
            result.update(native_frame=self.native_frame, localization_valid=healthy,
                          local_frame_ready=frame is not None, geographic_ground_truth=False,
                          pose=None, tracking_status=self.status)
            if self.pose:
                pose = dict(self.pose)
                pose['receive_age_s'] = max(0, self.clock()-self.pose_received)
                if T is not None:
                    from scipy.spatial.transform import Rotation
                    p = T[:3, :3] @ np.array(pose['position_native_m'])+T[:3, 3]
                    q = Rotation.from_matrix(T[:3, :3] @ Rotation.from_quat(pose['quaternion_native_xyzw']).as_matrix()).as_quat()
                    pose.update(position_enu_m=p.tolist(), position_neu_m=p[[1, 0, 2]].tolist(),
                                quaternion_enu_xyzw=q.tolist())
                result['pose'] = pose
            for w in result['waypoints']:
                if T is not None:
                    p = T[:3, :3] @ np.array(w['position_native_m'])+T[:3, 3]
                    w['position_enu_m'], w['position_neu_m'] = p.tolist(), p[[1, 0, 2]].tolist()
            i = result['next_index']
            result['next_waypoint'] = result['waypoints'][i] if i < len(result['waypoints']) else None
            result['target_valid'] = bool(healthy and frame and result['active'] and result['next_waypoint'])
            demo_path=self.directory/'demo.json'
            if demo_path.is_file():
                try:
                    demo=json.loads(demo_path.read_text())
                    if demo.get('map_id')==self.map_id and demo.get('frame_revision')==self.state['frame_revision']:
                        demo['running']=bool(demo.get('running') and 0<=self.clock()-demo.get('heartbeat_monotonic',-math.inf)<=1.5)
                        result['demo']=demo
                except (OSError,ValueError,TypeError):
                    pass
            return result

    def command(self, request):
        with self.lock:
            if request.get('map_id') != self.map_id or request.get('revision') != self.state['revision']:
                raise Conflict('Map identity or mission revision changed; refresh before editing')
            op = request.get('operation')
            if op == 'set_frame':
                T = manual_frame(request['origin_native_m'], request['north_point_native_m'], request['up_native'])
                if self.state['waypoints']:
                    raise ValueError('Clear the mission before changing its coordinate frame')
                self.state['frame_revision'] += 1
                self.state['local_frame'] = dict(frame_id='local_enu', map_id=self.map_id,
                    definition='Manually selected origin and North heading; not surveyed geographic ground truth',
                    origin_native_m=xyz(request['origin_native_m']).tolist(),
                    north_point_native_m=xyz(request['north_point_native_m']).tolist(),
                    up_native=xyz(request['up_native']).tolist(), T_local_native_map=T.tolist())
                self.state['active'] = False
            elif op == 'add_waypoint':
                if not self.state['local_frame']:
                    raise ValueError('Choose the map origin, North heading and Up before adding waypoints')
                if len(self.state['waypoints']) >= 128:
                    raise ValueError('Mission is limited to 128 waypoints')
                heading = float(request.get('heading_deg_north', 0))
                radius = float(request.get('acceptance_radius_m', .5))
                if not math.isfinite(heading) or not .1 <= radius <= 5:
                    raise ValueError('Require finite heading and acceptance radius from 0.1 to 5 m')
                self.state['waypoints'].append(dict(id=len(self.state['waypoints']),
                    position_native_m=xyz(request['position_native_m']).tolist(),
                    yaw_enu_rad=math.remainder(math.pi/2-math.radians(heading), 2*math.pi),
                    acceptance_radius_m=radius))
                self.state['active'] = False
            elif op == 'clear':
                self.state.update(waypoints=[], next_index=0, active=False)
            elif op == 'pause':
                self.state['active'] = False
            elif op == 'switch_demo_scene':
                from .demo_control import submit
                self.state['demo_request']=submit(request.get('scene'))
                self.state['active']=False
            elif op == 'activate':
                if not self.state['local_frame'] or not self._healthy() or self.state['next_index'] >= len(self.state['waypoints']):
                    raise ValueError('Activation requires a defined frame, fresh localization and an unfinished mission')
                self.state['active'] = True
            elif op == 'mark_reached':
                view = self.snapshot()
                if not view['target_valid']:
                    raise ValueError('No active target with fresh localization')
                w = view['next_waypoint']
                if np.linalg.norm(np.array(w['position_native_m'])-np.array(self.pose['position_native_m'])) > w['acceptance_radius_m']:
                    raise ValueError('Camera is outside the selected waypoint acceptance radius')
                self.state['next_index'] += 1
                if self.state['next_index'] == len(self.state['waypoints']):
                    self.state['active'] = False
            else:
                raise ValueError('Unknown mission operation')
            self.state['revision'] += 1
            self._save()
            return self.snapshot()
