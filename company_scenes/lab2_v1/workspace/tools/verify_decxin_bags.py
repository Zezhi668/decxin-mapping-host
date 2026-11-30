#!/usr/bin/env python3
"""Read-only SQLite integrity, rosbag2 reading, and full CDR payload validation."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sqlite3
import sys

import rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message
import yaml


def verify(bag):
    result = {'bag': str(bag), 'databases': [], 'errors': [], 'message_counts': {}}
    print('Checking ' + bag.name, flush=True)
    for path in sorted(bag.glob('*.db3')):
        detail = {'name': path.name, 'bytes': path.stat().st_size}
        try:
            connection = sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)
            try:
                check = connection.execute('PRAGMA integrity_check').fetchall()
                detail['integrity_check'] = [row[0] for row in check]
                if check != [('ok',)]:
                    result['errors'].append(path.name + ': SQLite integrity check failed')
            finally:
                connection.close()
        except sqlite3.Error as error:
            detail['integrity_check'] = str(error)
            result['errors'].append(path.name + ': ' + str(error))
        result['databases'].append(detail)
    if not result['databases']:
        result['errors'].append('No SQLite databases')
    metadata_path = bag / 'metadata.yaml'
    if not metadata_path.exists():
        result['errors'].append('metadata.yaml is missing')
    if result['errors']:
        result['status'] = 'FAIL'
        print(json.dumps({'bag': bag.name, 'status': 'FAIL', 'errors': result['errors']}), flush=True)
        return result
    metadata = yaml.safe_load(metadata_path.read_text())['rosbag2_bagfile_information']
    result['duration_seconds'] = metadata['duration']['nanoseconds'] / 1e9
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(bag), storage_id='sqlite3'),
                rosbag2_py.ConverterOptions('', ''))
    classes = {topic.name: get_message(topic.type) for topic in reader.get_all_topics_and_types()}
    counts = Counter()
    header_info = {}
    receipt_info = {}
    stereo_stamps = {'/decxin/left/image_raw': set(), '/decxin/right/image_raw': set()}
    invalid = 0
    while reader.has_next():
        name, data, received = reader.read_next()
        counts[name] += 1
        receipt = receipt_info.setdefault(name, {'first_ns': received, 'last_ns': received,
            'max_gap_ns': 0, 'nonincreasing_stamps': 0})
        if counts[name] > 1:
            gap = received - receipt['last_ns']
            receipt['max_gap_ns'] = max(receipt['max_gap_ns'], gap)
            receipt['nonincreasing_stamps'] += int(gap <= 0)
        receipt['last_ns'] = received
        try:
            message = deserialize_message(data, classes[name])
            stamp = message.header.stamp
            if not 0 <= stamp.nanosec < 10**9:
                raise ValueError('Invalid header timestamp')
            timestamp = stamp.sec * 10**9 + stamp.nanosec
            info = header_info.setdefault(name, {'first_ns': timestamp, 'last_ns': timestamp,
                'max_gap_ns': 0, 'nonincreasing_stamps': 0})
            if counts[name] > 1:
                gap = timestamp - info['last_ns']
                info['max_gap_ns'] = max(info['max_gap_ns'], gap)
                info['nonincreasing_stamps'] += int(gap <= 0)
            info['last_ns'] = timestamp
            if name.endswith('/image_raw'):
                if name in stereo_stamps:
                    stereo_stamps[name].add(timestamp)
                channels = {'bgr8': 3, 'rgb8': 3, 'mono8': 1}.get(message.encoding)
                if channels is None or message.width <= 0 or message.height <= 0:
                    raise ValueError('Unexpected image geometry or encoding')
                if message.step < message.width * channels or len(message.data) != message.height * message.step:
                    raise ValueError('Truncated image payload')
            elif name == '/decxin/imu':
                values = [getattr(vector, axis) for vector in
                          (message.angular_velocity, message.linear_acceleration) for axis in ('x', 'y', 'z')]
                if not all(math.isfinite(value) for value in values):
                    raise ValueError('Nonfinite IMU sample')
        except Exception as error:
            invalid += 1
            if len(result['errors']) < 10:
                result['errors'].append(f'{name} message {counts[name]}: {error}')
    del reader
    expected = {item['topic_metadata']['name']: item['message_count']
                for item in metadata['topics_with_message_count']}
    if dict(counts) != expected or sum(counts.values()) != metadata['message_count']:
        result['errors'].append('Database counts differ from metadata')
    result.update({'status': 'FAIL' if result['errors'] else 'PASS', 'message_counts': dict(counts),
        'invalid_cdr_messages': invalid, 'header_timestamps': header_info,
        'receipt_timestamps': receipt_info,
        'sensor_durations_seconds': {name: (info['last_ns'] - info['first_ns']) / 1e9
                                    for name, info in header_info.items()},
        'matched_stereo_timestamps': len(stereo_stamps['/decxin/left/image_raw'] & stereo_stamps['/decxin/right/image_raw']),
        'left_only_timestamps': len(stereo_stamps['/decxin/left/image_raw'] - stereo_stamps['/decxin/right/image_raw']),
        'right_only_timestamps': len(stereo_stamps['/decxin/right/image_raw'] - stereo_stamps['/decxin/left/image_raw']),
        'all_messages_deserialized': True})
    print(json.dumps({'bag': bag.name, 'status': result['status'], 'counts': dict(counts),
        'duration_seconds': result['duration_seconds'], 'errors': result['errors']}), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bags', nargs='*', type=Path)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    bags = args.bags or sorted(Path('/home/gkk/ros2_ws/datasets_decxin').iterdir())
    results = []
    for bag in bags:
        if not bag.is_dir() or bag.name.startswith('.'):
            continue
        try:
            results.append(verify(bag.resolve()))
        except Exception as error:
            results.append({'bag': str(bag.resolve()), 'status': 'FAIL', 'errors': [str(error)]})
    args.report.write_text(json.dumps(results, indent=2) + '\n')
    return 0 if results and all(item['status'] == 'PASS' for item in results) else 1


if __name__ == '__main__':
    sys.exit(main())
