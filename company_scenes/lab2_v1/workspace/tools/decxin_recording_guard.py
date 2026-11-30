#!/usr/bin/env python3
"""Check recording storage and detect committed-message stalls without DDS."""
import argparse
import errno
import fcntl
import json
import os
from pathlib import Path
import re
import sqlite3
import sys
import time

from decxin_bag_metadata import MetadataCheckpoint, finalize_bag, recover_directory

TOPICS = ('/decxin/left/image_raw', '/decxin/right/image_raw', '/decxin/imu',
          '/decxin/left/camera_info', '/decxin/right/camera_info')
STORAGE_FAILURE = 78


def sync_finalized_bag(bag):
    """Rebuild metadata atomically and fsync before acknowledging save."""
    finalize_bag(bag)


def storage_error(directory, reserve_bytes):
    existing = directory
    while not existing.exists() and existing != existing.parent:
        existing = existing.parent
    try:
        fs = os.statvfs(existing)
        if fs.f_flag & os.ST_RDONLY:
            return f'Recording filesystem is read-only: {existing}'
        free = fs.f_bavail * fs.f_frsize
        if free < reserve_bytes:
            return f'Recording stopped with {free / 2**30:.2f} GiB free; reserve is {reserve_bytes / 2**30:.2f} GiB'
    except OSError as error:
        return f'Cannot access recording filesystem: {error}'
    return None


def latest_timestamps(bag):
    def sequence(path):
        match = re.search(r'_(\d+)\.db3$', path.name)
        return int(match[1]) if match else -1
    paths = sorted(bag.glob('*.db3'), key=sequence)
    latest = {}
    # The newly opened split may not yet contain a complete topic/message set.
    for path in reversed(paths[-2:]):
        connection = sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True, timeout=0.5)
        try:
            names = dict(connection.execute('SELECT id,name FROM topics'))
            for topic_id, timestamp in connection.execute(
                    'SELECT topic_id,timestamp FROM messages ORDER BY id DESC LIMIT 1000'):
                name = names.get(topic_id)
                if name in TOPICS and name not in latest:
                    latest[name] = timestamp
        finally:
            connection.close()
    return latest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, required=True)
    parser.add_argument('--reserve-gib', type=float, default=5)
    parser.add_argument('--bag', type=Path)
    parser.add_argument('--stale-seconds', type=float, default=20)
    parser.add_argument('--status-file', type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--finalize', action='store_true', help='Atomically rebuild and fsync metadata for a closed bag')
    mode.add_argument('--recover', action='store_true', help='Recover interrupted bags in a dataset directory under the recorder lock')
    parser.add_argument('--lock-fd', type=int, help='Inherited recorder lock descriptor (internal)')
    parser.add_argument('--checkpoint-seconds', type=float, default=5)
    args = parser.parse_args()
    if args.reserve_gib < 0 or args.stale_seconds <= 0 or args.checkpoint_seconds <= 0:
        parser.error('reserve must be nonnegative; stale and checkpoint intervals must be positive')
    if args.finalize or args.recover:
        try:
            if args.finalize:
                sync_finalized_bag(args.directory)
            else:
                lock_stream = None
                try:
                    descriptor = args.lock_fd
                    if descriptor is None:
                        lock_stream = (Path(__file__).resolve().parent.parent / '.decxin-recording.lock').open('a')
                        descriptor = lock_stream.fileno()
                    try:
                        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        print('ERROR: stop the active DECXIN recorder before recovery', file=sys.stderr)
                        return 75
                    recover_directory(args.directory)
                finally:
                    if lock_stream:
                        lock_stream.close()
            return 0
        except OSError as error:
            print(f'ERROR: bag could not be flushed to storage: {error}', file=sys.stderr)
            return STORAGE_FAILURE if error.errno in (errno.EROFS, errno.ENOSPC, errno.EDQUOT, errno.EIO) else 1
        except Exception as error:
            print(f'ERROR: bag metadata could not be rebuilt: {error}', file=sys.stderr)
            return 1
    progress = {topic: time.monotonic() for topic in TOPICS}
    stamps = {}
    last_database_error = None
    checkpoint = MetadataCheckpoint(args.bag) if args.bag else None
    next_checkpoint = 0
    last_checkpoint = time.monotonic()
    checkpoint_announced = False
    while True:
        message = storage_error(args.directory, args.reserve_gib * 2**30)
        code = STORAGE_FAILURE if message else 0
        if not message and args.bag:
            now = time.monotonic()
            try:
                latest = latest_timestamps(args.bag)
                last_database_error = None
                for topic, timestamp in latest.items():
                    if stamps.get(topic) != timestamp:
                        stamps[topic] = timestamp
                        progress[topic] = now
            except (sqlite3.Error, OSError) as error:
                last_database_error = str(error)
            stalled = [topic for topic, touched in progress.items() if now - touched > args.stale_seconds]
            if stalled:
                message = f'No new committed messages for {args.stale_seconds:g}s on: ' + ', '.join(stalled)
                if last_database_error:
                    message += f'; database: {last_database_error}'
                code = 1
            if not message and now >= next_checkpoint:
                try:
                    info = checkpoint.write()
                    last_checkpoint = time.monotonic()
                    if not checkpoint_announced:
                        print(f'Durable metadata checkpoint active: every {args.checkpoint_seconds:g}s; '
                              f'{info["message_count"]} committed messages in first snapshot', flush=True)
                        checkpoint_announced = True
                except OSError as error:
                    if error.errno in (errno.EROFS, errno.ENOSPC, errno.EDQUOT, errno.EIO):
                        message, code = f'Metadata checkpoint storage failure: {error}', STORAGE_FAILURE
                    else:
                        last_database_error = str(error)
                except (sqlite3.Error, ValueError) as error:
                    # A new split can briefly have no schema or committed data.
                    last_database_error = str(error)
                next_checkpoint = time.monotonic() + args.checkpoint_seconds
                if not message and time.monotonic() - last_checkpoint > args.stale_seconds:
                    message, code = f'Metadata checkpoint failed for {args.stale_seconds:g}s: {last_database_error}', 1
        if message:
            print('ERROR: ' + message, file=sys.stderr, flush=True)
            if args.status_file:
                try:
                    args.status_file.write_text(json.dumps({'exit_status': code, 'reason': message,
                        'time_ns': time.time_ns()}, indent=2) + '\n')
                except OSError:
                    pass
            return code
        if not args.bag:
            return 0
        time.sleep(min(2, max(0.05, next_checkpoint - time.monotonic())))


if __name__ == '__main__':
    sys.exit(main())
