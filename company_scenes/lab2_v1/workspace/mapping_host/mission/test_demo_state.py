import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from mapping_host.mission.demo_state import DemoState
from mapping_host.mission.core import Mission
from mapping_host.mission import demo_control

class DemoStateTest(unittest.TestCase):
    def fixture(self):
        points=[dict(stamp_ns=int((2+i)*1e9),position_native_m=[float(i),0.,0.],camera_forward_native=[1.,0.,0.]) for i in range(3)]
        route=dict(waypoints=points,native_frame='reference_map_0_0',recording_first_exposure_stamp_ns=1_000_000_000,trim=dict(requested_end_s=5.))
        T=np.eye(4);T[:3,:3]=[[0,-1,0],[1,0,0],[0,0,1]];T[:3,3]=[1,2,3]
        m=DemoState(route,T,'abc:0:0','scene/local_enu',0,1)
        status=dict(reference_atlas_sha256='abc',reference_map_id=0,reference_init_kf_id=0,reference_aligned=True,tracking_ok=True,pose_observed=True)
        return m,status
    def test_measured_enu_pose_fixed_task_and_stale_hold(self):
        m,s=self.fixture();m.ingest_status(s,10)
        self.assertTrue(m.ingest_pose('reference_map_0_0',2_000_000_000,[0,0,0],[0,0,0,1],10))
        m.acknowledge(2_100_000_000);v=m.snapshot(10)
        self.assertEqual(v['sensor_position_enu_m'],[1.,2.,3.]);self.assertEqual(v['task_position_enu_m'],[1.,4.,3.])
        self.assertEqual(v['trajectory_position_enu_m'],[1.,3.,3.]);self.assertEqual(v['self_check_status'],1)
        stale=m.snapshot(12);self.assertEqual(stale['self_check_status'],0)
        self.assertEqual(stale['robot_trajectory_position_enu_m'],stale['sensor_position_enu_m'])
        self.assertEqual(stale['sensor_velocity_enu_mps'],[0,0,0])
    def test_other_scene_cannot_reuse_pose_or_advance_schedule(self):
        m,s=self.fixture();m.ingest_status(dict(s,reference_atlas_sha256='other'),10)
        self.assertFalse(m.ingest_pose('reference_map_0_0',2_000_000_000,[0,0,0],[0,0,0,1],10))
        m.acknowledge(200_000_000_000);self.assertEqual(m.index,0)
        m.ingest_status(dict(s,reference_map_id=2),10);self.assertEqual(m.snapshot(10)['self_check_status'],0)
    def test_waypoint_order_does_not_jump_on_sparse_clock_updates(self):
        m,_=self.fixture();m.acknowledge(4_000_000_000);self.assertEqual(m.index,1);self.assertFalse(m.snapshot(1)['completed'])
        m.acknowledge(4_100_000_000);self.assertEqual(m.index,2);self.assertTrue(m.snapshot(1)['completed'])
        m.acknowledge(3_000_000_000);self.assertEqual(m.index,2)
    def test_scene_switch_is_explicit_and_keeps_mission_paused(self):
        with tempfile.TemporaryDirectory() as d:
            m=Mission(dict(bundle_id='abc',map_id=0,init_kf_id=0,native_frame='reference_map_0_0'),d)
            with patch('mapping_host.mission.demo_control.submit',return_value={'scene':'lab'}) as submit:
                v=m.command(dict(operation='switch_demo_scene',scene='lab',map_id=m.map_id,revision=0))
                submit.assert_called_once_with('lab');self.assertFalse(v['active'])
            with self.assertRaises(ValueError):demo_control.submit('unknown')

if __name__=='__main__':unittest.main()
