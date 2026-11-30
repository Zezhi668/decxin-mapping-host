#!/usr/bin/env python3
"""Expose reference pose and a shared mission, without commanding an autopilot.

Run after sourcing ROS 2: python3 -m mapping_host.mission.onboard BUNDLE.
The API binds only to localhost. Ground access uses an SSH reverse tunnel.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import threading

from .core import Mission
from .service import make_server, token_file, service_lock
from .routing import DEFAULT_OUTPUT_NAMESPACE, output_namespace, output_routes


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('bundle', type=Path)
    p.add_argument('--directory', type=Path)
    p.add_argument('--port', type=int, default=8091)
    p.add_argument('--output-namespace', type=output_namespace, default=DEFAULT_OUTPUT_NAMESPACE,
                   help='Absolute ROS namespace for mission/pose/waypoint outputs')
    p.add_argument('--no-ros', action='store_true', help='Run only the mission API, for offline map planning')
    a = p.parse_args()
    routes = output_routes(a.output_namespace)
    service_info = dict(ros_bridge=False, ros_domain_id=int(os.environ.get('ROS_DOMAIN_ID', '0')),
                        vehicle_commands_enabled=False, **routes)
    bundle = a.bundle.resolve()
    manifest = json.loads((bundle/'reference_bundle.json').read_text())
    atlas = bundle/'atlas/Map.osa'
    digest = hashlib.sha256()
    with atlas.open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    if digest.hexdigest() != manifest['bundle_id']:
        raise ValueError('Mission reference atlas does not match the bundle identity')
    directory = (a.directory or bundle/'mission').resolve()
    lock_handle = service_lock(directory)
    mission = Mission(manifest, directory)
    server = make_server(mission, token_file(directory/'api_token'), a.port,
                         service_info=lambda: dict(service_info))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    print(json.dumps(dict(service='DECXIN reference mission', bind=f'127.0.0.1:{a.port}',
        map_id=mission.map_id, directory=str(directory), vehicle_commands_enabled=False,
        ros_bridge_requested=not a.no_ros, **routes)), flush=True)
    try:
        if a.no_ros:
            thread.join()
            return
        import rclpy
        from rclpy.node import Node
        from rclpy.qos import QoSProfile, DurabilityPolicy
        from geometry_msgs.msg import PoseStamped, Vector3Stamped
        from std_msgs.msg import String
        rclpy.init()

        class Bridge(Node):
            def __init__(self):
                super().__init__('decxin_reference_mission', namespace=a.output_namespace)
                self.status_sub = self.create_subscription(String, '/orb_slam3_si/status', self.status, 10)
                self.pose_sub = self.create_subscription(PoseStamped, '/orb_slam3_si/reference_pose', self.pose, 10)
                qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
                self.mission_pub = self.create_publisher(String, routes['output_topics']['mission'], qos)
                self.pose_pub = self.create_publisher(PoseStamped, routes['output_topics']['pose_enu'], 10)
                # NEU has a negative handedness; publish positions only, never
                # relabel an ENU quaternion as a NEU orientation.
                self.neu_pub = self.create_publisher(Vector3Stamped, routes['output_topics']['position_neu'], 10)
                self.target_pub = self.create_publisher(PoseStamped, routes['output_topics']['next_waypoint'], 10)
                self.timer = self.create_timer(.1, self.publish)

            def status(self, message):
                try:
                    mission.ingest_status(json.loads(message.data))
                except (ValueError, TypeError) as e:
                    self.get_logger().warning(str(e))

            def pose(self, message):
                t, q = message.pose.position, message.pose.orientation
                try:
                    mission.ingest_pose(frame=message.header.frame_id,
                        stamp_ns=message.header.stamp.sec*1000000000+message.header.stamp.nanosec,
                        position=[t.x, t.y, t.z], quaternion_xyzw=[q.x, q.y, q.z, q.w])
                except ValueError as e:
                    self.get_logger().warning(str(e))

            def publish(self):
                state = mission.snapshot()
                msg = String(); msg.data = json.dumps(state, allow_nan=False)
                self.mission_pub.publish(msg)
                if state['localization_valid'] and state['local_frame_ready']:
                    msg = PoseStamped(); msg.header.frame_id = routes['output_frames']['enu']
                    sec, ns = divmod(state['pose']['stamp_ns'], 1000000000)
                    msg.header.stamp.sec, msg.header.stamp.nanosec = sec, ns
                    msg.pose.position.x, msg.pose.position.y, msg.pose.position.z = state['pose']['position_enu_m']
                    q = state['pose']['quaternion_enu_xyzw']
                    msg.pose.orientation.x, msg.pose.orientation.y, msg.pose.orientation.z, msg.pose.orientation.w = q
                    self.pose_pub.publish(msg)
                    neu = Vector3Stamped(); neu.header = msg.header
                    neu.header.frame_id = routes['output_frames']['neu']
                    neu.vector.x, neu.vector.y, neu.vector.z = state['pose']['position_neu_m']
                    self.neu_pub.publish(neu)
                if state['target_valid']:
                    target = state['next_waypoint']
                    msg = PoseStamped(); msg.header.frame_id = routes['output_frames']['enu']; msg.header.stamp = self.get_clock().now().to_msg()
                    msg.pose.position.x, msg.pose.position.y, msg.pose.position.z = target['position_enu_m']
                    msg.pose.orientation.z, msg.pose.orientation.w = math.sin(target['yaw_enu_rad']/2), math.cos(target['yaw_enu_rad']/2)
                    self.target_pub.publish(msg)

        node = Bridge()
        service_info['ros_bridge'] = True
        print(json.dumps(dict(event='ros_bridge_ready', **service_info)), flush=True)
        try:
            rclpy.spin(node)
        finally:
            service_info['ros_bridge'] = False
            node.destroy_node()
            rclpy.try_shutdown()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        server.server_close()
        lock_handle.close()


if __name__ == '__main__':
    main()
