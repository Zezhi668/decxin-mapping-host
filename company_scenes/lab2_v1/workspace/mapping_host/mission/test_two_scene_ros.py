#!/usr/bin/env python3
"""Run two disposable scene bridges on an isolated ROS domain and private ports."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import Request, urlopen

from .routing import output_routes, validate_service


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    root = args.output.resolve(); root.mkdir(parents=True, exist_ok=False)
    os.environ['ROS_LOCALHOST_ONLY'] = '1'
    os.environ.setdefault('ROS_DOMAIN_ID', '103')
    os.environ['ROS_LOG_DIR'] = str(root/'ros_logs')
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, DurabilityPolicy
    from geometry_msgs.msg import PoseStamped
    from std_msgs.msg import String
    rclpy.init(); node = Node('two_scene_routing_fixture')
    status_pub = node.create_publisher(String, '/orb_slam3_si/status', 10)
    pose_pub = node.create_publisher(PoseStamped, '/orb_slam3_si/reference_pose', 10)
    scenes, processes, logs, subscriptions = [], [], [], []
    received, poses, unexpected = {}, {}, []
    qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    subscriptions.append(node.create_subscription(String, '/decxin/reference/mission', unexpected.append, qos))

    def request(scene, path, value=None):
        token = (scene['bundle']/'mission/api_token').read_text().strip()
        req = Request(f"http://127.0.0.1:{scene['port']}"+path,
                      data=json.dumps(value).encode() if value is not None else None,
                      headers={'Authorization': 'Bearer '+token, 'Content-Type': 'application/json'})
        with urlopen(req, timeout=1) as response:
            return json.load(response)

    def command(scene, operation, **values):
        state = request(scene, '/state')
        return request(scene, '/command', dict(operation=operation, map_id=state['map_id'],
                                              revision=state['revision'], **values))

    def spin_until(predicate, seconds=15):
        deadline = time.monotonic()+seconds
        while not predicate():
            if any(process.poll() is not None for process in processes):
                raise RuntimeError('A test bridge exited; inspect service logs')
            if time.monotonic() > deadline:
                raise TimeoutError('Expected two-scene state did not arrive')
            rclpy.spin_once(node, timeout_sec=.02)

    try:
        for name in ('scene_a', 'scene_b'):
            bundle = root/name; (bundle/'atlas').mkdir(parents=True)
            atlas = name.encode(); (bundle/'atlas/Map.osa').write_bytes(atlas)
            digest = hashlib.sha256(atlas).hexdigest()
            manifest = dict(bundle_id=digest, map_id=0, init_kf_id=0, native_frame='reference_map_0_0')
            (bundle/'reference_bundle.json').write_text(json.dumps(manifest))
            with socket.socket() as sock:
                sock.bind(('127.0.0.1', 0)); port = sock.getsockname()[1]
            namespace = f'/decxin/{name}/reference'
            scene = dict(bundle=bundle, port=port, namespace=namespace, digest=digest, name=name)
            scenes.append(scene)
            log = (root/(name+'.log')).open('w'); logs.append(log)
            processes.append(subprocess.Popen([sys.executable, '-m', 'mapping_host.mission.onboard',
                str(bundle), '--port', str(port), '--output-namespace', namespace], stdout=log, stderr=subprocess.STDOUT))
            subscriptions.append(node.create_subscription(String, namespace+'/mission',
                lambda message, key=name: received.update({key: json.loads(message.data)}), qos))
            subscriptions.append(node.create_subscription(PoseStamped, namespace+'/pose_enu',
                lambda message, key=name: poses.update({key: message}), 10))
        def ready():
            try:
                return (status_pub.get_subscription_count() == 2 and
                        all(request(scene, '/service')['ros_bridge'] for scene in scenes))
            except (OSError, URLError):
                return False
        spin_until(ready)
        for scene in scenes:
            validate_service(request(scene, '/service'), map_id=scene['digest']+':0:0',
                namespace=scene['namespace'], ros_domain_id=os.environ['ROS_DOMAIN_ID'])
            command(scene, 'set_frame', origin_native_m=[0, 0, 0], north_point_native_m=[0, 1, 0], up_native=[0, 0, 1])
            command(scene, 'add_waypoint', position_native_m=[1, 0, 0])
        current = [0]
        def feed():
            scene = scenes[current[0]]
            status = String(); status.data = json.dumps(dict(tracking_ok=True, pose_observed=True,
                reference_aligned=True, reference_atlas_sha256=scene['digest'], reference_map_id=0,
                reference_init_kf_id=0, map_id=8, init_kf_id=9, reference_frame_revision=1))
            status_pub.publish(status)
            pose = PoseStamped(); pose.header.frame_id = 'reference_map_0_0'
            pose.header.stamp = node.get_clock().now().to_msg()
            pose.pose.position.x = float(1+current[0]); pose.pose.orientation.w = 1.
            pose_pub.publish(pose)
        timer = node.create_timer(.05, feed)
        for index, scene in enumerate(scenes):
            current[0] = index
            def selected_only():
                return all(request(item, '/state')['localization_valid'] == (j == index)
                           for j, item in enumerate(scenes))
            spin_until(selected_only)
            command(scene, 'activate')
            spin_until(lambda: all(name in received for name in ('scene_a', 'scene_b')) and
                       received[scene['name']]['target_valid'] and scene['name'] in poses)
            for item in scenes:
                assert received[item['name']]['map_id'] == item['digest']+':0:0'
            assert poses[scene['name']].header.frame_id == output_routes(scene['namespace'])['output_frames']['enu']
            if index:
                assert not request(scenes[0], '/state')['active']
        timer.cancel()
        spin_until(lambda: all(not request(scene, '/state')['target_valid'] for scene in scenes))
        assert not unexpected, 'Namespaced services published to the legacy global mission topic'
        assert node.count_publishers('/decxin/reference/mission') == 0
        result = dict(fixture_only=True, scenes=2, shared_slam_inputs=True, scene_specific_ros_outputs=True,
                      no_global_mission_interleaving=True, separate_enu_frames=True,
                      only_matching_atlas_localizes=True, switching_scene_pauses_previous_mission=True,
                      authenticated_live_bridge_metadata=True, stale_pose_pauses=True,
                      vehicle_outputs_enabled=False)
        (root/'IntegrationCheck.json').write_text(json.dumps(result, indent=2)+'\n')
        print(json.dumps(result, indent=2))
    finally:
        for process in processes:
            if process.poll() is None:
                process.send_signal(signal.SIGINT)
        for process in processes:
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill(); process.wait()
        for log in logs:
            log.close()
        node.destroy_node(); rclpy.try_shutdown()


if __name__ == '__main__':
    main()
