"""Exercise the persistent mission boundary, coordinates and localization gating."""
import json
from pathlib import Path
import tempfile
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np

from mapping_host.mission.core import Conflict, Mission, manual_frame
from mapping_host.mission.service import make_server, service_lock


class MissionTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.now = 10.
        self.bundle = dict(bundle_id='atlas-sha', map_id=3, init_kf_id=7,
                           native_frame='reference_map_3_7')
        self.m = Mission(self.bundle, self.temp.name, clock=lambda: self.now)

    def tearDown(self):
        self.temp.cleanup()

    def command(self, op, **values):
        return self.m.command(dict(operation=op, map_id=self.m.map_id,
            revision=self.m.snapshot()['revision'], **values))

    def setup_frame(self):
        self.command('set_frame', origin_native_m=[1, 2, 3],
            north_point_native_m=[1, 3, 3], up_native=[0, 0, 1])

    def healthy(self, stamp=1000000000, position=(1, 2, 3), revision=1):
        self.m.ingest_status(dict(tracking_ok=True, pose_observed=True, reference_aligned=True,
            reference_atlas_sha256=self.bundle['bundle_id'],
            reference_map_id=3, reference_init_kf_id=7, map_id=9, init_kf_id=10,
            reference_alignment_revision=revision, reference_frame_revision=revision))
        self.m.ingest_pose(frame=self.bundle['native_frame'], stamp_ns=stamp,
            position=position, quaternion_xyzw=[0, 0, 0, 1])

    def test_manual_frame_preserves_metres_and_enu_handedness(self):
        T = manual_frame([1, 2, 3], [2, 2, 4], [0, 0, 1])
        np.testing.assert_allclose(T @ [1, 2, 3, 1], [0, 0, 0, 1])
        np.testing.assert_allclose(T @ [2, 2, 3, 1], [0, 1, 0, 1])
        np.testing.assert_allclose(T @ [1, 1, 3, 1], [1, 0, 0, 1])
        self.assertAlmostEqual(np.linalg.det(T[:3, :3]), 1.)
        with self.assertRaises(ValueError):
            manual_frame([0, 0, 0], [0, 0, 5], [0, 0, 1])
        self.setup_frame(); self.healthy(position=[3, 5, 7])
        self.assertEqual(self.m.snapshot()['pose']['position_neu_m'], [3, 2, 4])
        self.assertFalse(self.m.snapshot()['geographic_ground_truth'])

    def test_shared_next_target_stale_localization_and_explicit_advance(self):
        self.setup_frame()
        self.command('add_waypoint', position_native_m=[1, 2, 3], heading_deg_north=90)
        self.command('add_waypoint', position_native_m=[2, 2, 3])
        with self.assertRaises(ValueError):
            self.command('activate')
        self.healthy(); state = self.command('activate')
        self.assertTrue(state['target_valid'])
        self.assertEqual(state['next_waypoint']['id'], 0)
        self.assertAlmostEqual(state['next_waypoint']['yaw_enu_rad'], 0.)
        state = self.command('mark_reached')
        self.assertEqual(state['next_waypoint']['id'], 1)
        with self.assertRaises(ValueError):
            self.command('mark_reached')
        self.now += 1.1
        self.assertFalse(self.m.snapshot()['target_valid'])
        self.assertFalse(self.m.snapshot()['active'])
        self.healthy(stamp=3000000000)
        self.assertFalse(self.m.snapshot()['active'])

    def test_revision_compare_and_swap_and_restart_preserve_plan(self):
        self.setup_frame()
        revision = self.m.snapshot()['revision']
        self.command('add_waypoint', position_native_m=[1, 2, 3])
        with self.assertRaises(Conflict):
            self.m.command(dict(operation='clear', map_id=self.m.map_id, revision=revision))
        self.healthy(); self.command('activate')
        restarted = Mission(self.bundle, self.temp.name, clock=lambda: self.now)
        self.assertEqual(len(restarted.snapshot()['waypoints']), 1)
        self.assertFalse(restarted.snapshot()['active'])
        with self.assertRaises(ValueError):
            Mission(dict(self.bundle, bundle_id='another-atlas'), self.temp.name)
        with self.assertRaises(ValueError):
            self.setup_frame()

    def test_wrong_reference_jump_and_alignment_change_pause(self):
        self.setup_frame(); self.command('add_waypoint', position_native_m=[1, 2, 3])
        self.healthy(); self.command('activate')
        with self.assertRaises(ValueError):
            self.m.ingest_pose(frame='different', stamp_ns=1010000000,
                position=[1, 2, 3], quaternion_xyzw=[0, 0, 0, 1])
        with self.assertRaises(ValueError):
            self.m.ingest_pose(frame=self.bundle['native_frame'], stamp_ns=1010000000,
                position=[5, 2, 3], quaternion_xyzw=[0, 0, 0, 1])
        self.assertFalse(self.m.snapshot()['target_valid'])
        self.healthy(stamp=1020000000); self.command('activate')
        self.healthy(stamp=1030000000, revision=2)
        self.assertFalse(self.m.snapshot()['active'])
        bad = dict(self.m.status, reference_init_kf_id=99)
        self.m.ingest_status(bad)
        self.assertFalse(self.m.snapshot()['localization_valid'])
        bad = dict(self.m.status, reference_init_kf_id=7, reference_atlas_sha256='another-atlas')
        self.m.ingest_status(bad)
        self.assertFalse(self.m.snapshot()['localization_valid'])

    def test_http_authentication_and_revision_conflicts(self):
        server = make_server(self.m, 'test-only-token', 0)
        thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
        base = f'http://127.0.0.1:{server.server_port}'
        try:
            with self.assertRaises(HTTPError) as ctx:
                urlopen(base+'/state')
            self.assertEqual(ctx.exception.code, 401)
            request = Request(base+'/state', headers={'Authorization': 'Bearer test-only-token'})
            with urlopen(request) as response:
                self.assertEqual(json.load(response)['map_id'], self.m.map_id)
            request = Request(base+'/command', data=json.dumps(dict(operation='clear',
                map_id=self.m.map_id, revision=-1)).encode(),
                headers={'Authorization': 'Bearer test-only-token', 'Content-Type': 'application/json'})
            with self.assertRaises(HTTPError) as ctx:
                urlopen(request)
            self.assertEqual(ctx.exception.code, 409)
        finally:
            server.shutdown(); server.server_close(); thread.join()

    def test_one_service_owns_the_persistent_state_directory(self):
        handle = service_lock(self.temp.name)
        try:
            with self.assertRaises(ValueError):
                service_lock(self.temp.name)
        finally:
            handle.close()
        next_handle = service_lock(self.temp.name)
        next_handle.close()

    def test_normal_correction_updates_do_not_change_the_fixed_map_frame(self):
        self.setup_frame(); self.command('add_waypoint', position_native_m=[1, 2, 3])
        self.healthy(); self.command('activate')
        self.m.ingest_status(dict(self.m.status, reference_alignment_revision=999))
        self.assertTrue(self.m.snapshot()['active'])
        self.m.ingest_status(dict(self.m.status, reference_frame_revision=2))
        self.assertFalse(self.m.snapshot()['active'])


if __name__ == '__main__':
    unittest.main()
