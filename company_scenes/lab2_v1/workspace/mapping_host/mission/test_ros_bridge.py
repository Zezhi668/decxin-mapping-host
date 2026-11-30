#!/usr/bin/env python3
"""Isolated ROS/API integration fixture; never connects to an autopilot."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time
from urllib.request import Request, urlopen


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('atlas', type=Path)
    p.add_argument('output', type=Path)
    a = p.parse_args()
    root = a.output.resolve(); root.mkdir(parents=True, exist_ok=False)
    bundle = root/'bundle'; (bundle/'atlas').mkdir(parents=True)
    atlas = a.atlas.resolve(); (bundle/'atlas/Map.osa').symlink_to(atlas)
    digest = hashlib.sha256(atlas.read_bytes()).hexdigest()
    manifest = dict(bundle_id=digest, map_id=0, init_kf_id=0, native_frame='reference_map_0_0')
    (bundle/'reference_bundle.json').write_text(json.dumps(manifest))
    os.environ['ROS_LOCALHOST_ONLY'] = '1'
    os.environ.setdefault('ROS_DOMAIN_ID', '101')
    os.environ['ROS_LOG_DIR'] = str(root/'ros_logs')
    import rclpy
    from rclpy.node import Node
    from geometry_msgs.msg import PoseStamped, Vector3Stamped
    from std_msgs.msg import String
    from rclpy.qos import QoSProfile, DurabilityPolicy
    rclpy.init(); node = Node('mission_fixture_test')
    status_pub = node.create_publisher(String, '/orb_slam3_si/status', 10)
    pose_pub = node.create_publisher(PoseStamped, '/orb_slam3_si/reference_pose', 10)
    received = {}
    qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    subscribers = [node.create_subscription(String, '/decxin/reference/mission',
        lambda m: received.update(mission=json.loads(m.data)), qos),
        node.create_subscription(PoseStamped, '/decxin/reference/pose_enu', lambda m: received.update(pose=m), 10),
        node.create_subscription(Vector3Stamped, '/decxin/reference/position_neu', lambda m: received.update(neu=m), 10),
        node.create_subscription(PoseStamped, '/decxin/reference/next_waypoint', lambda m: received.update(target=m), 10)]
    token = None
    with (root/'service.log').open('w') as log:
        process = subprocess.Popen(['python3', '-m', 'mapping_host.mission.onboard', str(bundle), '--port', '18093'], stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic()+20
            while not (bundle/'mission/api_token').exists() or not status_pub.get_subscription_count():
                if process.poll() is not None:
                    raise RuntimeError('Bridge startup failed')
                if time.monotonic()>deadline:
                    raise TimeoutError('Bridge discovery failed')
                rclpy.spin_once(node, timeout_sec=.05)
            token = (bundle/'mission/api_token').read_text().strip()
            def request(path, value=None):
                req = Request('http://127.0.0.1:18093'+path,
                    data=json.dumps(value).encode() if value is not None else None,
                    headers={'Authorization': 'Bearer '+token, 'Content-Type': 'application/json'})
                with urlopen(req, timeout=2) as response:
                    return json.load(response)
            def command(operation, **values):
                state = request('/state')
                return request('/command', dict(operation=operation, map_id=state['map_id'], revision=state['revision'], **values))
            command('set_frame', origin_native_m=[1, 2, 3], north_point_native_m=[2, 2, 3], up_native=[0, 0, 1])
            command('add_waypoint', position_native_m=[3, 1, 4])
            command('add_waypoint', position_native_m=[4, 1, 4])
            valid_hash = [digest]
            def feed():
                msg = String(); msg.data = json.dumps(dict(tracking_ok=True, pose_observed=True,
                    reference_aligned=True, reference_atlas_sha256=valid_hash[0],
                    reference_map_id=0, reference_init_kf_id=0, map_id=8, init_kf_id=9,
                    reference_alignment_revision=1, reference_frame_revision=1))
                status_pub.publish(msg)
                pose = PoseStamped(); pose.header.frame_id = 'reference_map_0_0'; pose.header.stamp = node.get_clock().now().to_msg()
                pose.pose.position.x, pose.pose.position.y, pose.pose.position.z = 3., 1., 4.
                pose.pose.orientation.w = 1.; pose_pub.publish(pose)
            timer = node.create_timer(.05, feed)
            def spin_until(predicate, seconds=5):
                deadline = time.monotonic()+seconds
                while not predicate():
                    if time.monotonic()>deadline:
                        raise TimeoutError('Expected ROS/API state did not arrive')
                    rclpy.spin_once(node, timeout_sec=.02)
            spin_until(lambda: request('/state')['localization_valid'])
            command('activate')
            spin_until(lambda: received.get('mission', {}).get('target_valid') and all(k in received for k in ['pose', 'neu', 'target']))
            pose, neu, target = received['pose'], received['neu'], received['target']
            assert [pose.pose.position.x, pose.pose.position.y, pose.pose.position.z] == [1., 2., 1.]
            assert [neu.vector.x, neu.vector.y, neu.vector.z] == [2., 1., 1.]
            assert [target.pose.position.x, target.pose.position.y, target.pose.position.z] == [1., 2., 1.]
            state = command('mark_reached'); assert state['next_waypoint']['id'] == 1
            valid_hash[0] = 'wrong-atlas'
            spin_until(lambda: not request('/state')['localization_valid'])
            assert not request('/state')['active']
            valid_hash[0] = digest
            spin_until(lambda: request('/state')['localization_valid'])
            assert not request('/state')['active']
            command('activate'); timer.cancel()
            spin_until(lambda: not request('/state')['target_valid'])
            assert not request('/state')['active']
            result = dict(fixture_only=True, ros_bridge=True, api_revision_control=True,
                camera_enu_neu_conversion=True, shared_next_waypoint=True,
                wrong_atlas_pauses=True, stale_localization_pauses=True, no_automatic_resume=True,
                vehicle_outputs_enabled=False)
            (root/'IntegrationCheck.json').write_text(json.dumps(result, indent=2)+'\n')
            print(json.dumps(result, indent=2))
        finally:
            process.send_signal(signal.SIGINT)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill(); process.wait()
            node.destroy_node(); rclpy.try_shutdown()


if __name__ == '__main__':
    main()
