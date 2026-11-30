#!/usr/bin/env python3
"""AprilGrid visibility feedback and keyboard-triggered raw ROS2 calibration bags."""
import argparse
from collections import OrderedDict, deque
import csv
import json
import os
from pathlib import Path
import select
import signal
import subprocess
import sys
import tempfile
import time

import cv2
import numpy as np
import rclpy
from rclpy.signals import SignalHandlerOptions
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image, Imu
from cv_bridge import CvBridge

from prepare_decxin_aprilgrid import atomic_json
from decxin_imu_health import ImuHealth, imu_values

WORKSPACE = Path(__file__).resolve().parents[1]
DURATIONS = {'stationary': 15, 'stereo': 90, 'inertial': 90}
GUIDANCE = {
    'stationary': 'Keep the complete rig STILL on a stable surface, facing the target.',
    'stereo': 'Move slowly: centre, edges, corners; vary distance and tilt; pause at each pose.',
    'inertial': 'Move the WHOLE rig: pitch, yaw, roll and translation; vary speed; keep tags visible.',
}


def atomic_preview_png(path, image):
    """Publish a complete preview so the monitor never reads a partial PNG."""
    path = Path(path)
    descriptor, temporary = tempfile.mkstemp(prefix=f'.{path.name}.', suffix='.png', dir=path.parent)
    os.close(descriptor)
    temporary = Path(temporary)
    try:
        if not cv2.imwrite(str(temporary), image):
            raise OSError(f'Could not encode preview PNG: {path}')
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def monitor_previews_visible(session):
    """Block capture while a live monitor still displays camera target images."""
    try:
        monitor = json.loads((session / 'monitor_state.json').read_text())
        age = time.time() - float(monitor.get('timestamp_unix', 0))
        return (monitor.get('active') is True and 0 <= age < 3
                and monitor.get('images_hidden') is not True)
    except (OSError, ValueError, TypeError, AttributeError):
        return False


def recording_result(record_path, stage, code, quality_reason=None):
    """Keep rejected raw bags, but never report them as valid saved calibration."""
    metadata_exists = (record_path / 'metadata.yaml').is_file()
    if not quality_reason and code != 0:
        quality_reason = f'Recorder exited with status {code}'
    if not quality_reason and not metadata_exists:
        quality_reason = 'Recording metadata is missing'
    result = {'exit_status': code, 'metadata_exists': metadata_exists,
              'bag': str(record_path), 'stage': stage,
              'quality_valid': quality_reason is None, 'quality_reason': quality_reason}
    feedback = (f'INVALID {stage} recording retained for diagnosis: {quality_reason}. '
                'Reconnect the camera USB cable and check IMU health before retrying.'
                if quality_reason else
                f'SAVED {stage} bag. Next: S for stereo views, I for camera+IMU motion.')
    return result, feedback


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session', type=Path, required=True)
    parser.add_argument('--printed-target', action='store_true',
                        help='Use a measured printed board; type P/S/I/Q then Enter in this terminal')
    parser.add_argument('--terminal-controls', action='store_true',
                        help='Enable P/S/I/Q plus Enter while using the displayed target')
    args = parser.parse_args()
    session = args.session.expanduser().resolve()
    session.mkdir(parents=True, exist_ok=True)
    try:
        target = json.loads((session / 'target.json').read_text())
        tag_columns, tag_rows = int(target['tag_columns']), int(target['tag_rows'])
        border_bits = int(target['black_border_bits'])
        if target.get('family') != 'tag36h11' or min(tag_columns, tag_rows, border_bits) <= 0:
            raise ValueError('Expected a tag36h11 target with positive grid dimensions and border size')
        if args.printed_target and target.get('physical_size_verified') is not True:
            raise ValueError('Measure the printed tag edge and verify target.json before printed-target capture')
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.error(f'Invalid session target.json: {exc}')
    tag_count = tag_columns * tag_rows
    required_tags = min(tag_count, max(tag_columns, tag_rows) + 1)
    (session / 'capture_controller.pid').write_text(str(os.getpid()) + '\n')
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    parameters = cv2.aruco.DetectorParameters_create()
    parameters.markerBorderBits = border_bits
    parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    bridge = CvBridge()
    pending = {'left': OrderedDict(), 'right': OrderedDict()}
    latest = None
    image_counts = {'left': 0, 'right': 0}
    imu = deque(maxlen=2000)
    imu_health = ImuHealth()
    imu_count = 0
    stopping = False
    recording = None
    record_log = None
    record_path = None
    active_stage = None
    active_log = None
    started = None
    active_quality_reason = None
    seen_request = time.time()
    last_measurement = time.monotonic()
    last_counts = (0, 0, 0)
    last_detect = 0.
    last_tags = [0, 0]
    last_pair_seen = 0.
    last_imu_seen = 0.
    terminal_open = args.printed_target or args.terminal_controls
    terminal_buffer = ''
    feedback = 'WAITING for P/S/I to start recording. Aim both lenses at the AprilGrid; Q stops a recording.'
    if terminal_open:
        print('Capture controls: P = 15 s stationary, S = 90 s stereo, '
              'I = 90 s camera + IMU, Q = finish current bag; press Enter after the letter. '
              'Ctrl+C exits after finalizing the bag.', flush=True)

    def stop_signal(*_):
        nonlocal stopping
        stopping = True
    signal.signal(signal.SIGINT, stop_signal)
    signal.signal(signal.SIGTERM, stop_signal)
    rclpy.init(args=[], signal_handler_options=SignalHandlerOptions.NO)
    node = rclpy.create_node('decxin_aprilgrid_capture_feedback')
    def image_callback(side, message):
        nonlocal latest
        image_counts[side] += 1
        stamp = message.header.stamp.sec * 1000000000 + message.header.stamp.nanosec
        other_side = 'right' if side == 'left' else 'left'
        pending[side][stamp] = message
        if stamp in pending[other_side]:
            other = pending[other_side].pop(stamp)
            pending[side].pop(stamp)
            latest = (stamp, message if side == 'left' else other, other if side == 'left' else message)
        while len(pending[side]) > 30:
            pending[side].popitem(last=False)
    def imu_callback(message):
        nonlocal imu_count, last_imu_seen
        imu_count += 1
        last_imu_seen = time.monotonic()
        imu_health.add(imu_values(message), last_imu_seen)
        stamp = message.header.stamp.sec + message.header.stamp.nanosec * 1e-9
        imu.append((stamp, message.linear_acceleration.x, message.linear_acceleration.y,
                    message.linear_acceleration.z, message.angular_velocity.x,
                    message.angular_velocity.y, message.angular_velocity.z))
    image_qos = QoSProfile(depth=30, reliability=ReliabilityPolicy.RELIABLE)
    subscriptions = [node.create_subscription(Image, '/decxin/' + side + '/image_raw',
        lambda message, s=side: image_callback(s, message), image_qos) for side in ['left', 'right']]
    subscriptions.append(node.create_subscription(Imu, '/decxin/imu', imu_callback,
        QoSProfile(depth=2000, reliability=ReliabilityPolicy.RELIABLE)))
    detector_report = []
    try:
        while not stopping:
            rclpy.spin_once(node, timeout_sec=.01)
            now = time.monotonic()
            focus_active = False
            try:
                focus = json.loads((session / 'focus_mode.json').read_text())
                focus_active = focus.get('active', False) and time.time() - focus.get('timestamp_unix', 0) < 5
            except (OSError, ValueError):
                pass
            if not args.printed_target and (session / 'display_state.json').exists():
                display = json.loads((session / 'display_state.json').read_text())
                if time.time() - display['timestamp_unix'] > 5 and not focus_active:
                    print('Target window closed; stopping capture controller.', flush=True)
                    break
            request_path = session / 'capture_request.json'
            if terminal_open or '\n' in terminal_buffer:
                try:
                    if terminal_open:
                        readable, _, _ = select.select([sys.stdin], [], [], 0)
                        if readable:
                            chunk = os.read(sys.stdin.fileno(), 4096).decode(errors='replace')
                            if not chunk:
                                terminal_open = False
                            terminal_buffer += chunk
                    if '\n' in terminal_buffer:
                        command, terminal_buffer = terminal_buffer.split('\n', 1)
                        stages = {'p': 'stationary', 's': 'stereo', 'i': 'inertial', 'q': 'stop'}
                        stage = stages.get(command.strip().lower())
                        if stage:
                            atomic_json(request_path, {'stage': stage, 'requested_unix': time.time()})
                        elif command.strip():
                            print('Use P, S, I or Q followed by Enter; Ctrl+C exits.', flush=True)
                except (OSError, ValueError):
                    terminal_open = False
                    print('Terminal controls unavailable; capture_request.json controls remain active.', flush=True)
            if request_path.exists():
                request = json.loads(request_path.read_text())
                if request['requested_unix'] > seen_request:
                    seen_request = request['requested_unix']
                    stage = request['stage']
                    if stage == 'stop' and recording and recording.poll() is None:
                        recording.send_signal(signal.SIGINT)
                        feedback = 'Finalizing the current bag. Please wait.'
                    elif stage in DURATIONS and recording is None:
                        display = None
                        if not args.printed_target:
                            try:
                                display = json.loads((session / 'display_state.json').read_text())
                            except (OSError, ValueError):
                                pass
                        current_target = json.loads((session / 'target.json').read_text())
                        if focus_active:
                            feedback = 'Close the focus preview before recording; it contains duplicate target images.'
                        elif monitor_previews_visible(session):
                            feedback = 'Start with the board or monitor P/S/I controls so camera previews can pause.'
                        elif args.printed_target and current_target.get('physical_size_verified') is not True:
                            feedback = 'Printed target size has not been physically verified; recording blocked.'
                        elif not args.printed_target and (not display or not display.get('native_size_verified')):
                            feedback = 'Target window size is incorrect; recording blocked.'
                        elif (min(image_counts.values()) < 10 or imu_count < 100
                              or now - last_pair_seen > 3 or now - last_imu_seen > 3):
                            feedback = 'Waiting for both cameras and IMU; recording has not started.'
                        elif not imu_health.snapshot(now)['valid_for_start']:
                            feedback = imu_health.snapshot(now)['message'] + ' Recording blocked.'
                        elif stage != 'stationary' and min(last_tags) < required_tags:
                            feedback = f'Recording blocked: hold still and get at least {required_tags} clear tags in EACH eye first.'
                        else:
                            suffix = time.strftime('%H%M%S')
                            record_path = session / f'{stage}_{suffix}'
                            active_log = session / f'{stage}_{suffix}_recorder.log'
                            record_log = active_log.open('w')
                            command = ['bash', str(WORKSPACE / 'record_decxin_bag.sh'), '--existing-driver',
                                       '--duration', str(DURATIONS[stage]), '--output', str(record_path)]
                            recording = subprocess.Popen(command, stdout=record_log, stderr=subprocess.STDOUT,
                                                         start_new_session=True)
                            active_stage, started = stage, None
                            active_quality_reason = None
                            feedback = f'Preparing {stage} recording; wait for RECORDING before moving.'
                            atomic_json(session / f'{stage}_{suffix}_input.json', {
                                'stage': stage, 'duration_s': DURATIONS[stage], 'command': command,
                                'target': current_target, 'printed_target': args.printed_target,
                                'image_timestamp_shift_applied': False, 'fresh_calibration': True})
                    elif stage in DURATIONS:
                        feedback = 'A recording is already active. Q stops it; wait before starting another.'
            if recording is not None:
                failure = imu_health.recording_failure(now)
                if failure and active_quality_reason is None and recording.poll() is None:
                    active_quality_reason = 'IMU INVALID: ' + failure
                    recording.send_signal(signal.SIGINT)
                    feedback = active_quality_reason + '. Finalizing invalid bag; reconnect camera USB before retrying.'
                text = active_log.read_text()
                if started is None and 'Recording all five topics to:' in text:
                    started = time.monotonic()
                if recording.poll() is not None:
                    code = recording.returncode
                    record_log.close()
                    result, feedback = recording_result(record_path, active_stage, code, active_quality_reason)
                    atomic_json(record_path.with_name(record_path.name + '_exit.json'), result)
                    recording = record_log = active_stage = started = None
                    active_quality_reason = None
                elif started is not None and active_quality_reason is None:
                    remaining = max(0, DURATIONS[active_stage] - (time.monotonic() - started))
                    feedback = f'RECORDING {active_stage}: {remaining:.0f}s remaining. ' + GUIDANCE[active_stage]
            if now - last_detect >= .7:
                last_detect = now
                counts = [image_counts['left'], image_counts['right'], imu_count]
                elapsed = max(now - last_measurement, .001)
                rates = [(a-b)/elapsed for a, b in zip(counts, last_counts)]
                last_measurement, last_counts = now, counts
                tags = list(last_tags)
                if latest is not None:
                    stamp, left, right = latest
                    latest = None
                    for side, message, index in [('left', left, 0), ('right', right, 1)]:
                        gray = bridge.imgmsg_to_cv2(message, desired_encoding='mono8')
                        corners, ids, _ = cv2.aruco.detectMarkers(gray, dictionary, parameters=parameters)
                        tags[index] = len({int(i) for i in ids.flatten() if 0 <= int(i) < tag_count}) if ids is not None else 0
                        atomic_preview_png(session / f'latest_{side}.png', gray)
                        annotated = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
                        if ids is not None:
                            cv2.aruco.drawDetectedMarkers(annotated, corners, ids)
                        atomic_preview_png(session / f'latest_{side}_detections.png', annotated)
                    detector_report.append([stamp, *tags, *rates])
                    last_tags, last_pair_seen = list(tags), now
                cameras_live = now - last_pair_seen <= 3
                imu_live = now - last_imu_seen <= 3
                stale_sensors = []
                if not cameras_live:
                    stale_sensors.append('stereo cameras')
                    tags = [0, 0]
                if not imu_live:
                    stale_sensors.append('IMU')
                sensor_status = ('NO LIVE SENSOR DATA: ' + ', '.join(stale_sensors) + ' | '
                                 if stale_sensors else '')
                tag_status = (f'Tags L/R {tags[0]}/{tag_count} {tags[1]}/{tag_count}'
                              if cameras_live else 'Tags L/R unavailable (no recent stereo pair)')
                acceleration = (float(np.median(np.linalg.norm(np.array(imu)[:, 1:4], axis=1)))
                                if imu and imu_live else None)
                health_status = imu_health.snapshot(now)
                imu_warning = (health_status['message'] + ' | '
                               if health_status['state'] in ('invalid', 'stale') else '')
                atomic_json(session / 'preview_status.json', {
                    'message': sensor_status + tag_status + ' | ' + imu_warning + feedback,
                    'camera_hz': rates[:2], 'imu_hz': rates[2], 'imu_acceleration_norm_m_s2': acceleration,
                    'imu_health': health_status,
                    'exact_pair_tag_counts': tags, 'recording_stage': active_stage,
                    'last_request_unix': seen_request,
                    'timestamp_unix': time.time()})
                print(f'{sensor_status}L/R tags={tags}; image Hz={rates[:2]}; IMU Hz={rates[2]:.1f}; '
                      f'{imu_warning}{feedback}', flush=True)
    finally:
        if recording is not None and recording.poll() is None:
            recording.send_signal(signal.SIGINT)
            try:
                recording.wait(timeout=40)
            except subprocess.TimeoutExpired:
                recording.terminate()
                recording.wait(timeout=10)
        if record_log is not None:
            record_log.close()
        if recording is not None:
            result, feedback = recording_result(record_path, active_stage, recording.returncode,
                                                 active_quality_reason)
            atomic_json(record_path.with_name(record_path.name + '_exit.json'), result)
        with (session / 'visibility.csv').open('w') as stream:
            writer = csv.writer(stream)
            writer.writerow(['timestamp_ns', 'left_tags', 'right_tags', 'left_hz', 'right_hz', 'imu_hz'])
            writer.writerows(detector_report)
        node.destroy_node()
        rclpy.shutdown()
        atomic_json(session / 'preview_status.json', {'message': 'Capture controller stopped. Saved bags remain in the session directory.'})


if __name__ == '__main__':
    main()
