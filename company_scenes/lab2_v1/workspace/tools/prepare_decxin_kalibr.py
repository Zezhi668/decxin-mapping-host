#!/usr/bin/env python3
"""Prepare a selected ROS2 motion bag for Kalibr without modifying recordings.

The noise configuration is an explicit prior, not an estimate from a short
stationary recording. Obtain unit-specific noise/random walk with a separate
long stationary Allan-deviation measurement when needed.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import yaml

from decxin_imu_health import imu_values, invalid_imu_reason

NOISE_KEYS = ('gyroscope_noise_density', 'gyroscope_random_walk',
              'accelerometer_noise_density', 'accelerometer_random_walk')
TOPICS = {'/decxin/left/image_raw': 'sensor_msgs/msg/Image',
          '/decxin/right/image_raw': 'sensor_msgs/msg/Image',
          '/decxin/imu': 'sensor_msgs/msg/Imu'}


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4*1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def convert_bag(source, destination):
    from rosbags.highlevel import AnyReader
    from rosbags.rosbag1 import Writer
    from rosbags.typesys import Stores, get_typestore

    store = get_typestore(Stores.ROS2_HUMBLE)
    ros1_store = get_typestore(Stores.ROS1_NOETIC)
    counts = dict.fromkeys(TOPICS, 0)
    timestamps = {topic: [] for topic in TOPICS}
    temporary = destination.with_suffix('.partial.bag')
    if destination.exists() or temporary.exists():
        raise FileExistsError(f'Calibration bag already exists: {destination} (or partial file); use a new session')
    try:
        with AnyReader([source], default_typestore=store) as reader, Writer(temporary) as writer:
            connections = [c for c in reader.connections if c.topic in TOPICS]
            if set(c.topic for c in connections) != set(TOPICS):
                raise ValueError('Motion recording must contain raw left/right images and /decxin/imu')
            output_connections = {}
            for connection in connections:
                if connection.msgtype != TOPICS[connection.topic]:
                    raise ValueError(f'Unexpected message type for {connection.topic}: {connection.msgtype}')
                if connection.topic not in output_connections:
                    output_connections[connection.topic] = writer.add_connection(
                        connection.topic, connection.msgtype, typestore=ros1_store)
            for connection, _, raw in reader.messages(connections=connections):
                msg = reader.deserialize(raw, connection.msgtype)
                stamp = int(msg.header.stamp.sec)*1_000_000_000 + int(msg.header.stamp.nanosec)
                topic = connection.topic
                if stamp <= 0 or (timestamps[topic] and stamp <= timestamps[topic][-1]):
                    raise ValueError(f'Non-increasing or invalid sensor timestamp in {topic}')
                if connection.msgtype.endswith('/Image'):
                    if (msg.width, msg.height) != (640, 512):
                        raise ValueError('Expected the deployment raw 640x512 camera geometry')
                else:
                    reason = invalid_imu_reason(imu_values(msg))
                    if reason:
                        raise ValueError(f'IMU INVALID at sensor time {stamp}: {reason}; '
                                         'source recording cannot calibrate the IMU')
                # Kalibr reads record timestamps. Use the original header time,
                # preserving both message values and unshifted sensor timing.
                writer.write(output_connections[topic], stamp, store.cdr_to_ros1(raw, connection.msgtype))
                timestamps[topic].append(stamp)
                counts[topic] += 1
        if min(counts.values()) < 30:
            raise ValueError(f'Too few calibration messages: {counts}')
        paired = len(set(timestamps['/decxin/left/image_raw']) & set(timestamps['/decxin/right/image_raw']))
        if paired < 30:
            raise ValueError(f'Only {paired} exact stereo timestamp pairs in motion recording')
        times = np.asarray(timestamps['/decxin/imu'], dtype=np.int64)
        intervals = np.diff(times)*1e-9
        rate = float(1/np.median(intervals))
        temporary.rename(destination)
        return {'message_counts': counts, 'exact_stereo_pairs': paired,
                'imu_update_rate_hz': rate, 'imu_max_gap_ms': float(intervals.max()*1000),
                'imu_duration_s': float((times[-1]-times[0])*1e-9),
                'timestamp_policy': 'ROS1 bag record time equals original ROS2 header time; no shift applied',
                'measurement_policy': 'Unmodified image and IMU sensor values; ROS2 CDR converted to ROS1 serialization'}
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def prepare(session, priors_path):
    selection = json.loads((session/'calibration_selection.json').read_text())
    target = json.loads((session/'target.json').read_text())
    stereo_path = session/'calibration/camchain_stereo.yaml'
    if not stereo_path.is_file():
        raise ValueError('Fit stereo first: python3 tools/calibrate_decxin_aprilgrid.py --session SESSION')
    chain = yaml.safe_load(stereo_path.read_text())
    noise = yaml.safe_load(priors_path.read_text())
    for key in NOISE_KEYS:
        value = noise.get(key)
        if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f'IMU priors require a positive finite {key}')
    source = Path(selection['runs']['inertial']['bag']).expanduser().resolve()
    out = session/'calibration/kalibr'
    out.mkdir(parents=True, exist_ok=True)
    destination = out/(source.name+'.bag')
    stats = convert_bag(source, destination)
    noise = {key: float(noise[key]) for key in NOISE_KEYS}
    noise.update(rostopic='/decxin/imu', update_rate=stats['imu_update_rate_hz'])
    (out/'imu.yaml').write_text('# Explicit noise/random-walk priors, not newly estimated by this preparation.\n'
                              + yaml.safe_dump(noise, sort_keys=False))
    (out/'camchain_stereo.yaml').write_text(yaml.safe_dump(chain, sort_keys=False))
    (out/'aprilgrid.yaml').write_text(yaml.safe_dump({
        'target_type': 'aprilgrid', 'tagCols': int(target['tag_columns']),
        'tagRows': int(target['tag_rows']), 'tagSize': float(target['tag_size_m']),
        'tagSpacing': float(target['tag_spacing_ratio'])}, sort_keys=False))
    report = {'source_bag': str(source), 'output_bag': destination.name,
              'output_bag_sha256': sha(destination), 'imu_noise_prior_source': str(priors_path),
              'imu_noise_prior_sha256': sha(priors_path), 'imu_noise_estimated': False,
              'physical_size_verified': bool(target['physical_size_verified']),
              'imu_model': 'calibrated',
              'imu_model_assumption': 'Driver already supplies calibrated SI angular velocity and acceleration; scales/misalignment are not estimated',
              **stats}
    (out/'preparation.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session', type=Path, required=True)
    parser.add_argument('--imu-priors', type=Path, required=True)
    args = parser.parse_args()
    prepare(args.session.expanduser().resolve(), args.imu_priors.expanduser().resolve())


if __name__ == '__main__':
    main()
