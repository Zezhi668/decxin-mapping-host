#!/usr/bin/env python3
"""Create a separate playback copy using sensor headers as bag timestamps.

Serialized messages and their header timestamps are preserved exactly. Only
SQLite messages.timestamp and regenerated bag metadata differ from the source.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import struct
import subprocess
import tempfile

SUPPORTED = {'sensor_msgs/msg/Image', 'sensor_msgs/msg/Imu', 'sensor_msgs/msg/CameraInfo'}


def payload_digest(connection):
    digest = hashlib.sha256()
    for row_id, topic_id, data in connection.execute('SELECT id,topic_id,data FROM messages ORDER BY id'):
        digest.update(struct.pack('<qq', row_id, topic_id))
        digest.update(data)
    return digest.hexdigest()


def header_timestamp(data):
    # ROS 2 Humble's CDR v1 encapsulation; these three message types start with Header.
    if len(data) < 12 or data[:2] not in (b'\x00\x00', b'\x00\x01'):
        raise ValueError('Unsupported or truncated CDR encapsulation')
    seconds, nanoseconds = struct.unpack_from('<iI' if data[1] else '>iI', data, 4)
    if seconds < 0 or nanoseconds >= 10**9:
        raise ValueError('Invalid sensor header timestamp')
    return seconds * 10**9 + nanoseconds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    source = args.source.resolve(); output = args.output.resolve()
    if output.exists():
        parser.error('Output already exists; source recordings are never overwritten')
    databases = sorted(source.glob('*.db3'), key=lambda p: int(re.search(r'_(\d+)\.db3$', p.name)[1]))
    if not databases:
        parser.error('Source contains no SQLite databases')
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix='.' + output.name + '.building_', dir=output.parent))
    report = {'source': str(source), 'output': str(output), 'policy': 'bag timestamp = original message.header.stamp',
              'serialized_payloads_changed': False, 'header_timestamps_changed': False, 'databases': []}
    try:
        for path in databases:
            print('Retiming ' + path.name, flush=True)
            original = sqlite3.connect(path.as_uri() + '?mode=ro', uri=True)
            derived = sqlite3.connect(temporary / path.name)
            try:
                types = {row[0] for row in original.execute('SELECT DISTINCT type FROM topics')}
                if not types <= SUPPORTED:
                    raise ValueError(f'Unsupported message types: {types - SUPPORTED}')
                # SQLite backup includes committed WAL content from interrupted bags.
                original.backup(derived)
                derived.execute('PRAGMA journal_mode=WAL')
                derived.execute('PRAGMA synchronous=FULL')
                updates = []
                digest = hashlib.sha256()
                for row_id, topic_id, data in original.execute('SELECT id,topic_id,data FROM messages ORDER BY id'):
                    digest.update(struct.pack('<qq', row_id, topic_id)); digest.update(data)
                    updates.append((header_timestamp(data), row_id))
                with derived:
                    derived.executemany('UPDATE messages SET timestamp=? WHERE id=?', updates)
                    if derived.execute("SELECT 1 FROM sqlite_master WHERE name='metadata'").fetchone():
                        derived.execute('DELETE FROM metadata')
                derived.execute('PRAGMA wal_checkpoint(TRUNCATE)')
                after = payload_digest(derived)
                if digest.hexdigest() != after:
                    raise ValueError('Serialized payload verification failed')
                report['databases'].append({'file': path.name, 'messages': len(updates),
                    'payload_sha256_before': digest.hexdigest(), 'payload_sha256_after': after})
            finally:
                original.close(); derived.close()
        if (source / 'decxin').is_dir():
            shutil.copytree(source / 'decxin', temporary / 'decxin')
        else:
            (temporary / 'decxin').mkdir()
        (temporary / 'decxin/sensor_time_replay.json').write_text(json.dumps(report, indent=2) + '\n')
        (temporary / 'decxin/SENSOR_TIME_REPLAY.txt').write_text(
            'Derived playback copy. Bag receipt timestamps now equal the original sensor header timestamps.\n'
            'Serialized images, IMU readings, CameraInfo, and header timestamps are byte-for-byte unchanged.\n'
            'Do not add or subtract camera/IMU calibration time offsets during this conversion.\n'
            'A downstream SLAM tool still applies its camera/IMU offset once, as usual.\n'
            'Copied source diagnostic logs describe the original recording timeline.\n')
        temporary.rename(output)
        subprocess.run(['ros2', 'bag', 'reindex', '-s', 'sqlite3', str(output)], check=True)
        subprocess.run(['python3', str(Path(__file__).with_name('decxin_recording_guard.py')),
                        '--directory', str(output), '--finalize'], check=True)
        print('Saved continuous sensor-time playback copy: ' + str(output), flush=True)
    except Exception:
        print('Incomplete derived copy retained for diagnosis: ' + str(output if output.exists() else temporary), flush=True)
        raise


if __name__ == '__main__':
    main()
