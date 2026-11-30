#!/usr/bin/env python3
"""Ubuntu RobotState UART receiver: JSON output, optionally republished to ROS 2.

Copy this file and robot_state_serial_protocol.py together onto the receiver.
Only --ros-topic requires ROS 2 and a locally built robot_interfaces package.
"""
import argparse
import copy
import json
import math
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src/uav_super_bridge/scripts'))
import serial
from robot_state_serial_protocol import FrameDecoder, require_float32_robot_state


class RosRelay:
    def __init__(self, topic, link_topic):
        # Keep the basic Ubuntu/JSON receiver independent of ROS installations.
        import rclpy
        from rclpy.qos import DurabilityPolicy, QoSProfile
        from robot_interfaces.msg import RobotState
        from std_msgs.msg import Bool
        require_float32_robot_state(RobotState)
        self.ros, self.state_type, self.bool_type = rclpy, RobotState, Bool
        self.ros.init(args=[])
        self.node = self.ros.create_node('robot_state_serial_receiver')
        self.publisher = self.node.create_publisher(RobotState, topic, 10)
        self.link_publisher = self.node.create_publisher(Bool, link_topic,
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.last_message = None
        self.link_ok = None
        self.set_link(False)

    def set_link(self, available):
        if available != self.link_ok:
            self.link_ok = available
            self.link_publisher.publish(self.bool_type(data=available))

    def receive(self, frame):
        msg = self.state_type()
        msg.header.frame_id = frame['header']['frame_id']
        msg.header.stamp.sec = frame['header']['stamp']['sec']
        msg.header.stamp.nanosec = frame['header']['stamp']['nanosec']
        for name in ('sensor_position', 'sensor_velocity', 'task_position',
                     'trajectory_position', 'trajectory_velocity'):
            setattr(msg, name, frame[name])
        msg.task_yaw, msg.self_check_status = frame['task_yaw'], frame['self_check_status']
        msg.sensor_yaw = frame['sensor_yaw']
        self.publisher.publish(msg)
        self.last_message = msg
        self.set_link(True)

    def unavailable(self):
        self.set_link(False)
        if self.last_message is not None:
            # One explicit failure notification, preserving the original sensor
            # timestamp and last position rather than inventing a fresh sample.
            msg = copy.deepcopy(self.last_message)
            msg.self_check_status = 0
            for name in ('sensor_velocity', 'trajectory_velocity'):
                setattr(msg, name, [0., 0., 0.])
            self.publisher.publish(msg)
            self.last_message = None

    def spin(self):
        self.ros.spin_once(self.node, timeout_sec=0)

    def close(self):
        if self.ros.ok():
            self.unavailable()
        self.node.destroy_node()
        if self.ros.ok():
            self.ros.shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', required=True, help='Receiver-side serial device')
    parser.add_argument('--baud', type=int, default=115200)
    parser.add_argument('--timeout', type=float, default=0.5, help='No-valid-packet watchdog, seconds')
    parser.add_argument('--ros-topic', help='Optional receiving-device ROS topic, e.g. /uav/robot_state')
    parser.add_argument('--link-topic', default='/uav/serial_link_ok', help='ROS Bool topic for reception freshness')
    parser.add_argument('--quiet', action='store_true', help='Suppress JSON output (useful with --ros-topic)')
    args = parser.parse_args()
    if args.baud <= 0 or not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error('--baud and --timeout must be positive; --timeout must be finite')
    relay = None
    if args.ros_topic:
        try:
            relay = RosRelay(args.ros_topic, args.link_topic)
        except (ImportError, ValueError) as error:
            parser.exit(2, f'ROS relay unavailable: {error}. Source ROS 2 and the locally built robot_interfaces workspace.\n')
    decoder = FrameDecoder()
    port = None
    last_valid = None
    last_sequence = None
    next_connect = 0.
    last_error = -math.inf
    try:
        while True:
            if relay is not None:
                relay.spin()
            now = time.monotonic()
            if last_valid is not None and now - last_valid > args.timeout:
                if relay is not None:
                    relay.unavailable()
                print('No valid RobotState packets: link timed out', file=sys.stderr, flush=True)
                decoder = FrameDecoder()
                last_valid = None
            if port is None:
                if now < next_connect:
                    time.sleep(0.01)
                    continue
                try:
                    port = serial.Serial(args.device, args.baud, bytesize=8, parity='N', stopbits=1,
                                         timeout=min(0.05, args.timeout/2), xonxoff=False,
                                         rtscts=False, dsrdtr=False, exclusive=True)
                    decoder = FrameDecoder()
                    print(f'Receiving RobotState float32 + sensor_yaw (A5 5B sync) on {args.device} at {args.baud} baud, 8N1', file=sys.stderr, flush=True)
                except (serial.SerialException, OSError) as error:
                    if now - last_error > 5:
                        print(f'Serial unavailable: {error}', file=sys.stderr, flush=True)
                        last_error = now
                    next_connect = now + 1.
                    continue
            try:
                data = port.read(max(1, min(port.in_waiting, 4096)))
            except (serial.SerialException, OSError) as error:
                if relay is not None:
                    relay.unavailable()
                print(f'Serial disconnected: {error}', file=sys.stderr, flush=True)
                port.close()
                port = None
                decoder = FrameDecoder()
                last_valid, last_sequence = None, None
                next_connect = time.monotonic() + 1.
                continue
            for state in decoder.feed(data):
                sequence = state['sequence']
                # A duplicated packet does not refresh the link watchdog. A
                # transmitter restart is accepted; its counter may restart at 0.
                if sequence == last_sequence:
                    continue
                last_sequence, last_valid = sequence, time.monotonic()
                if relay is not None:
                    relay.receive(state)
                if not args.quiet:
                    print(json.dumps(state), flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        if port is not None:
            port.close()
        if relay is not None:
            relay.close()


if __name__ == '__main__':
    main()
