#!/usr/bin/env python3
"""Durable ROS 2 Humble SQLite bag metadata, rebuilt from committed messages."""
from collections import Counter
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import sqlite3
import tempfile
import time

import yaml

METADATA = 'metadata.yaml'
CHECKPOINT = 'metadata.checkpoint.yaml'
INCOMPLETE = '.recording_incomplete'


def sync_directory(directory):
    descriptor = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def atomic_write(path, content):
    """Publish a complete, fsynced file without truncating the previous copy."""
    descriptor, temporary = tempfile.mkstemp(prefix='.' + path.name + '.', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(descriptor, 'w') as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        sync_directory(path.parent)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def database_paths(bag):
    def sequence(path):
        match = re.search(r'_(\d+)\.db3$', path.name)
        return (int(match[1]) if match else -1, path.name)
    return sorted(bag.glob('*.db3'), key=sequence)


def read_metadata(bag):
    """Reject empty, malformed, or incomplete file lists without touching data."""
    info = yaml.safe_load((bag / METADATA).read_text())['rosbag2_bagfile_information']
    if info['version'] != 5 or info['storage_identifier'] != 'sqlite3':
        raise ValueError('Expected ROS 2 Humble SQLite metadata version 5')
    paths = info['relative_file_paths']
    if not paths or set(paths) != {path.name for path in database_paths(bag)}:
        raise ValueError('Metadata file list differs from SQLite files')
    if any(not (bag / name).is_file() or (bag / name).stat().st_size == 0 for name in paths):
        raise ValueError('Metadata references an empty or missing database')
    if not isinstance(info['message_count'], int) or info['message_count'] <= 0:
        raise ValueError('Metadata lists no messages')
    if sum(item['message_count'] for item in info['topics_with_message_count']) != info['message_count']:
        raise ValueError('Metadata topic counts do not add up')
    int(info['starting_time']['nanoseconds_since_epoch'])
    int(info['duration']['nanoseconds'])
    return info


@dataclass
class DatabaseStats:
    identity: tuple
    last_id: int = 0
    topics: dict = field(default_factory=dict)
    counts: Counter = field(default_factory=Counter)
    first: int = None
    last: int = None


class MetadataCheckpoint:
    """Scan each committed row once; never copy image payloads or modify SQLite."""
    def __init__(self, bag):
        self.bag = Path(bag)
        self.databases = {}

    def mark_incomplete(self):
        marker = self.bag / INCOMPLETE
        if not marker.exists():
            atomic_write(marker, json.dumps({'started_ns': time.time_ns(), 'pid': os.getpid()}) + '\n')
            # Persist rosbag's newly created directory entry as well.
            sync_directory(self.bag.parent)

    def snapshot(self):
        paths = database_paths(self.bag)
        if not paths:
            raise ValueError('No SQLite database has been created yet')
        for path in paths:
            stat = path.stat()
            identity = (stat.st_dev, stat.st_ino)
            previous = self.databases.get(path.name)
            stats = previous if previous and previous.identity == identity else DatabaseStats(identity)
            connection = sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True, timeout=1)
            try:
                connection.execute('BEGIN')
                stats.topics = {row[0]: dict(zip(
                    ('name', 'type', 'serialization_format', 'offered_qos_profiles'), row[1:]))
                    for row in connection.execute(
                        'SELECT id,name,type,serialization_format,offered_qos_profiles FROM topics')}
                for row_id, topic_id, timestamp in connection.execute(
                        'SELECT id,topic_id,timestamp FROM messages WHERE id > ? ORDER BY id', (stats.last_id,)):
                    if topic_id not in stats.topics:
                        raise ValueError(f'{path.name}: message references unknown topic {topic_id}')
                    stats.counts[topic_id] += 1
                    stats.first = timestamp if stats.first is None else min(stats.first, timestamp)
                    stats.last = timestamp if stats.last is None else max(stats.last, timestamp)
                    stats.last_id = row_id
            finally:
                connection.close()
            self.databases[path.name] = stats
        topics, counts, files, starts, ends = {}, Counter(), [], [], []
        for path in paths:
            stats = self.databases[path.name]
            for topic_id, metadata in stats.topics.items():
                name = metadata['name']
                if name in topics and any(topics[name][key] != metadata[key]
                        for key in ('type', 'serialization_format')):
                    raise ValueError(f'Topic format changes between splits: {name}')
                topics[name] = metadata
                counts[name] += stats.counts[topic_id]
            count = sum(stats.counts.values())
            first = stats.first if count else 0
            duration = stats.last - first if count else 0
            files.append({'path': path.name, 'starting_time': {'nanoseconds_since_epoch': first},
                          'duration': {'nanoseconds': duration}, 'message_count': count})
            if count:
                starts.append(first)
                ends.append(stats.last)
        if not starts:
            raise ValueError('No committed messages yet')
        return {'version': 5, 'storage_identifier': 'sqlite3',
                'duration': {'nanoseconds': max(ends) - min(starts)},
                'starting_time': {'nanoseconds_since_epoch': min(starts)},
                'message_count': sum(counts.values()),
                'topics_with_message_count': [
                    {'topic_metadata': topics[name], 'message_count': counts[name]} for name in sorted(topics)],
                'compression_format': '', 'compression_mode': '',
                'relative_file_paths': [path.name for path in paths], 'files': files}

    def write(self):
        self.mark_incomplete()
        info = self.snapshot()
        content = yaml.safe_dump({'rosbag2_bagfile_information': info}, sort_keys=False)
        # Keep an independent copy even if the native recorder is killed while
        # truncating metadata.yaml during its own shutdown.
        atomic_write(self.bag / CHECKPOINT, content)
        atomic_write(self.bag / METADATA, content)
        return info


def sync_bag_files(bag):
    metadata = bag / METADATA
    files = [path for path in bag.rglob('*') if path.is_file() and path != metadata]
    for path in files + ([metadata] if metadata.exists() else []):
        with path.open('rb') as stream:
            os.fsync(stream.fileno())
    directories = [path for path in bag.rglob('*') if path.is_dir()]
    for directory in sorted(directories, key=lambda path: len(path.parts), reverse=True) + [bag, bag.parent]:
        sync_directory(directory)


def finalize_bag(bag):
    """Use closed databases as the authority, even when native metadata is absent."""
    bag = Path(bag)
    checkpoint = MetadataCheckpoint(bag)
    checkpoint.mark_incomplete()
    sync_bag_files(bag)
    info = checkpoint.write()
    read_metadata(bag)
    sync_bag_files(bag)
    # A crash before this last durable unlink forces an exact recount next boot.
    (bag / INCOMPLETE).unlink()
    sync_directory(bag)
    return info


def recover_directory(root):
    """Called under the recorder lock before opening a new recording."""
    recovered, failed = [], []
    for bag in sorted(root.iterdir()):
        if bag.name.startswith('.') or bag.is_symlink() or not bag.is_dir() or not database_paths(bag):
            continue
        needed = (bag / INCOMPLETE).exists()
        if not needed:
            try:
                read_metadata(bag)
            except (OSError, ValueError, TypeError, KeyError, yaml.YAMLError):
                needed = True
        if not needed:
            continue
        try:
            info = finalize_bag(bag)
            recovered.append(str(bag))
            print(f'Recovered metadata: {bag} ({info["message_count"]} committed messages)', flush=True)
        except OSError:
            # Storage failures must stop boot recording, rather than retry writes.
            raise
        except (ValueError, sqlite3.Error, yaml.YAMLError) as error:
            failed.append(str(bag))
            print(f'WARNING: could not recover {bag}: {error}; databases retained', flush=True)
    return {'recovered': recovered, 'failed': failed}
