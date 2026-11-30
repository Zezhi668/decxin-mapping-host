"""Scene selection must not reuse an offline-only or differently routed bridge."""
import json
from pathlib import Path
import tempfile
import threading
import unittest

from mapping_host.mission.core import Mission
from mapping_host.mission.routing import DEFAULT_OUTPUT_NAMESPACE, output_namespace, output_routes, validate_service
from mapping_host.mission.service import make_server
from tools.reference_scene import check_mission, resolve_scene


class RoutingTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.bundle = self.root/'maps/scene'
        (self.bundle/'atlas').mkdir(parents=True)
        (self.bundle/'calibration').mkdir()
        (self.bundle/'atlas/Map.osa').write_bytes(b'fixture')
        (self.bundle/'calibration/source.yaml').write_text('fixture')
        self.manifest = dict(bundle_id='fixture-sha', map_id=0, init_kf_id=0,
                             native_frame='reference_map_0_0')
        (self.bundle/'reference_bundle.json').write_text(json.dumps(self.manifest))
        (self.bundle/'OnboardInstallation.json').write_text(json.dumps(dict(
            bundle_id='fixture-sha', vocabulary_sha256_verified=True)))
        self.catalog = self.root/'catalog.json'
        self.catalog.write_text(json.dumps(dict(scenes=dict(scene_a=dict(
            bundle='maps/scene', mission_port=8093, output_namespace='/decxin/scene_a/reference')))))

    def tearDown(self):
        self.temp.cleanup()

    def test_named_selection_routes_explicitly_but_bundle_paths_keep_legacy_defaults(self):
        named = resolve_scene('scene_a', self.root, self.catalog)
        self.assertEqual((named['mission_port'], named['output_namespace']), (8093, '/decxin/scene_a/reference'))
        direct = resolve_scene(str(self.bundle), self.root, self.catalog)
        self.assertEqual((direct['mission_port'], direct['output_namespace']), (8091, DEFAULT_OUTPUT_NAMESPACE))
        self.assertEqual(named['bundle'], direct['bundle'])

    def test_ros_names_and_coordinate_frames_are_unambiguous(self):
        self.assertEqual(output_routes(DEFAULT_OUTPUT_NAMESPACE)['output_frames']['enu'], 'local_enu')
        a, b = output_routes('/decxin/scene_a/reference'), output_routes('/decxin/scene_b/reference')
        self.assertTrue(set(a['output_topics'].values()).isdisjoint(b['output_topics'].values()))
        self.assertNotEqual(a['output_frames']['enu'], b['output_frames']['enu'])
        for bad in ('/', 'relative', '/decxin//reference', '/decxin/012931', '/decxin/reference/', '/decxin/$bad'):
            with self.assertRaises(ValueError):
                output_namespace(bad)

    def test_bridge_reuse_requires_matching_identity_live_ros_and_full_routing(self):
        namespace = '/decxin/scene_a/reference'
        good = dict(map_id='fixture-sha:0:0', ros_bridge=True, ros_domain_id=0, **output_routes(namespace))
        validate_service(good, map_id='fixture-sha:0:0', namespace=namespace, ros_domain_id=0)
        for changes in (dict(ros_bridge=False), dict(map_id='other:0:0'),
                        dict(ros_domain_id=17), dict(output_namespace=DEFAULT_OUTPUT_NAMESPACE),
                        dict(output_topics={})): 
            with self.assertRaises(ValueError):
                validate_service(dict(good, **changes), map_id='fixture-sha:0:0', namespace=namespace, ros_domain_id=0)

    def test_authenticated_probe_rejects_planning_only_and_follows_bridge_readiness(self):
        mission = Mission(self.manifest, self.bundle/'mission')
        (self.bundle/'mission/api_token').write_text('fixture-token\n')
        namespace = '/decxin/scene_a/reference'
        info = dict(ros_bridge=False, ros_domain_id=0, **output_routes(namespace))
        server = make_server(mission, 'fixture-token', 0, service_info=lambda: dict(info))
        thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
        try:
            with self.assertRaisesRegex(ValueError, 'not a ready ROS bridge'):
                check_mission(self.bundle, server.server_port, namespace)
            info['ros_bridge'] = True
            self.assertEqual(check_mission(self.bundle, server.server_port, namespace), 0)
            with self.assertRaisesRegex(ValueError, 'different ROS output namespace'):
                check_mission(self.bundle, server.server_port, DEFAULT_OUTPUT_NAMESPACE)
            (self.bundle/'mission/api_token').write_text('wrong-token\n')
            with self.assertRaisesRegex(ValueError, 'rejected authentication'):
                check_mission(self.bundle, server.server_port, namespace)
        finally:
            server.shutdown(); server.server_close(); thread.join()


if __name__ == '__main__':
    unittest.main()
