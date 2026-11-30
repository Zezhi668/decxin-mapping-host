"""Data-driven portable scenes and verification of dense/reference replacements."""
import hashlib
import json
import math
import os
from pathlib import Path
import re

import numpy as np
import yaml

from .routing import output_namespace
from mapping_host.offline.dense_frame import load_dense_registration

ROOT = Path(__file__).resolve().parents[2]
GAUSSIAN = 'gaussian/point_cloud.ply'


def catalog_path(root=ROOT):
    return Path(os.environ.get('DECXIN_DEMO_SCENES', str(Path(root)/'maps/demo_scenes.json'))).resolve()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4*1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def relative_file(root, name):
    if not isinstance(name, str) or not name:
        raise ValueError('Use a workspace-relative asset path: ' + str(name))
    p = Path(name)
    if p.is_absolute() or '..' in p.parts:
        raise ValueError('Use a workspace-relative asset path: ' + str(name))
    path = Path(root)/p
    if not path.resolve().is_relative_to(Path(root).resolve()):
        raise ValueError('Asset escapes its directory: ' + name)
    return path


def load_catalog(path=None, root=ROOT):
    value = json.loads(Path(path or catalog_path(root)).read_text())
    if value.get('version') != 1 or not isinstance(value.get('scenes'), dict) or not value['scenes']:
        raise ValueError('Scene catalog requires version 1 and at least one scene')
    scenes, ports, namespaces, bundles = {}, set(), set(), set()
    for name, original in value['scenes'].items():
        if not re.fullmatch('[a-z][a-z0-9_]*', name) or name in ('stop', 'both', 'all', 'status'):
            raise ValueError('Scene IDs must be lowercase letters/numbers/underscores, and not control commands')
        entry = dict(original)
        if 'live_only' in entry and not isinstance(entry['live_only'], bool):
            raise ValueError('Scene live_only must be a boolean')
        relative_file(root, entry['bundle'])
        recording = entry.get('recording')
        if recording is None and not entry.get('live_only', False):
            raise ValueError('A replay scene requires a recording; use live_only for a live scene')
        if recording is not None:
            relative_file(root, recording)
        if (not Path(entry['bundle']).is_relative_to('maps') or
                recording is not None and not Path(recording).is_relative_to('datasets_decxin')):
            raise ValueError('Portable bundles belong under maps/, recordings under datasets_decxin/')
        if entry['bundle'] in bundles:
            raise ValueError('Each scene needs its own bundle/mission directory')
        port = entry['mission_port']
        namespace = output_namespace(entry['output_namespace'])
        if isinstance(port, bool) or not isinstance(port, int) or not 1024 <= port <= 65535 or port in ports:
            raise ValueError('Each scene needs a distinct mission port from 1024 to 65535')
        if namespace in namespaces:
            raise ValueError('Each scene needs a distinct ROS output namespace')
        if not isinstance(entry.get('label', name), str) or not entry.get('label', name).strip():
            raise ValueError('Scene label must be a nonempty string')
        entry.setdefault('label', name)
        entry.setdefault('imu_conversion', 'recorded')
        entry.setdefault('max_fps', 7.)
        if entry['imu_conversion'] not in ('recorded', 'legacy-gyro-to-st', 'legacy-all-to-st'):
            raise ValueError('Unsupported IMU conversion')
        if isinstance(entry['max_fps'], bool) or not isinstance(entry['max_fps'], (int, float)) or not math.isfinite(entry['max_fps']) or entry['max_fps'] <= 0:
            raise ValueError('Scene max_fps must be positive and finite')
        ports.add(port); namespaces.add(namespace); bundles.add(entry['bundle']); scenes[name] = entry
    return scenes


def inspect_gaussians(path, scan=True):
    """Classic 3DGS binary PLY, rather than an XYZ/RGB point cloud or mesh."""
    fields, count, format_name = [], None, None
    with Path(path).open('rb') as stream:
        if stream.readline().strip() != b'ply':
            raise ValueError('Gaussian asset must be a classic binary little-endian PLY')
        for _ in range(512):
            line = stream.readline().decode('ascii').strip()
            words = line.split()
            if line == 'end_header':
                offset = stream.tell(); break
            if not words or words[0] in ('comment', 'obj_info'):
                continue
            if words[0] == 'format':
                format_name = words[1:]
            elif words[0] == 'element':
                if words[1] != 'vertex' or count is not None:
                    raise ValueError('Use an uncompressed Gaussian vertex PLY, without mesh/chunk elements')
                count = int(words[2])
            elif words[0] == 'property':
                if len(words) != 3 or words[1] not in ('float', 'float32') or count is None:
                    raise ValueError('Gaussian PLY properties must be scalar float32')
                fields.append(words[2])
        else:
            raise ValueError('Missing or excessive Gaussian PLY header')
    required = ('x', 'y', 'z', 'f_dc_0', 'f_dc_1', 'f_dc_2', 'opacity',
                'scale_0', 'scale_1', 'scale_2', 'rot_0', 'rot_1', 'rot_2', 'rot_3')
    if (format_name != ['binary_little_endian', '1.0'] or not count or count < 0 or
            len(set(fields)) != len(fields) or not set(required).issubset(fields)):
        raise ValueError('PLY lacks Gaussian float32 position, SH color, opacity, scale or rotation fields')
    rest = {f for f in fields if f.startswith('f_rest_')}
    if len(rest) not in (0, 9, 24, 45) or rest != {'f_rest_'+str(i) for i in range(len(rest))}:
        raise ValueError('Unsupported spherical-harmonic coefficient layout')
    if Path(path).stat().st_size != offset + count*4*len(fields):
        raise ValueError('Gaussian PLY vertex count/payload size mismatch')
    if scan:
        vertices = np.memmap(path, mode='r', dtype=[(name, '<f4') for name in fields], offset=offset, shape=(count,))
        for begin in range(0, count, 65536):
            rows = vertices[begin:begin+65536]
            if any(not np.isfinite(rows[name]).all() for name in fields):
                raise ValueError('Gaussian PLY contains nonfinite values')
            norm = sum(rows['rot_'+str(i)].astype(float)**2 for i in range(4))
            if np.any(norm < 1e-12):
                raise ValueError('Gaussian PLY contains a zero rotation quaternion')
        del vertices
    return dict(gaussians=count, spherical_harmonics_degree={0:0, 9:1, 24:2, 45:3}[len(rest)])


def dense_to_reference(bundle, manifest):
    if not manifest.get('registration'):
        raise ValueError('A replacement requires an accepted reference-to-dense registration report')
    transform = load_dense_registration(bundle, manifest, GAUSSIAN).inverse()
    return dict(scale=transform.scale, rotation=transform.rotation.tolist(), translation=transform.translation.tolist())


def validate_scene(entry, root=ROOT, vocabulary=None, scan=True, require_recording=True):
    if require_recording and entry.get('live_only', False):
        raise ValueError('This scene is live-only; use start_company_viewer.sh or validate without a recording')
    bundle = relative_file(root, entry['bundle'])
    manifest = json.loads((bundle/'reference_bundle.json').read_text())
    artifacts = manifest['artifacts']
    for name in ('atlas/Map.osa', GAUSSIAN, 'calibration/source.yaml', 'poses/keyframes.txt',
                 'poses/dense_keyframes.txt', manifest.get('registration', '')):
        if not name or name not in artifacts:
            raise ValueError('Reference bundle lacks required artifact: ' + name)
    for name, record in artifacts.items():
        path = relative_file(bundle, name)
        if not path.is_file() or path.stat().st_size != record['bytes'] or sha(path) != record['sha256']:
            raise ValueError('Scene artifact checksum/size mismatch: ' + name)
    if manifest['bundle_id'] != artifacts['atlas/Map.osa']['sha256']:
        raise ValueError('Reference atlas identity mismatch')
    if vocabulary is not None and sha(vocabulary) != manifest['vocabulary_sha256']:
        raise ValueError('Reference vocabulary does not match this OPi')
    model = inspect_gaussians(bundle/GAUSSIAN, scan=scan)
    if model['gaussians'] != manifest['gaussians']:
        raise ValueError('Manifest Gaussian count differs from PLY')
    transform = dense_to_reference(bundle, manifest)
    directory = bundle/'trajectories/demo'
    route = json.loads((directory/'route.json').read_text())
    proof = json.loads((directory/'RouteManifest.json').read_text())
    for name, expected in proof['artifacts'].items():
        if sha(relative_file(directory, name)) != expected:
            raise ValueError('Route artifact checksum mismatch: ' + name)
    if ('route.json' not in proof['artifacts'] or route['atlas_sha256'] != manifest['bundle_id'] or
            proof['atlas_sha256'] != manifest['bundle_id'] or
            route['dense_ply_sha256'] != artifacts[GAUSSIAN]['sha256'] or
            proof['dense_ply_sha256'] != artifacts[GAUSSIAN]['sha256'] or
            route['source_trajectory_sha256'] != artifacts['poses/keyframes.txt']['sha256'] or
            route['native_frame'] != manifest['native_frame']):
        raise ValueError('Route belongs to a different dense/reference map; regenerate it for this bundle')
    points = route['waypoints']
    if not 2 <= len(points) <= 128 or route['waypoint_count'] != len(points):
        raise ValueError('Demo requires 2–128 ordered waypoints')
    previous = None
    for item in points:
        p, f = np.asarray(item['position_native_m']), np.asarray(item['camera_forward_native'])
        if (p.shape != (3,) or f.shape != (3,) or not np.isfinite(p).all() or not np.isfinite(f).all()
                or not np.isclose(np.linalg.norm(f), 1., atol=1e-3)
                or previous is not None and item['stamp_ns'] <= previous):
            raise ValueError('Route requires finite positions, unit viewing directions and increasing timestamps')
        previous = item['stamp_ns']
    if not 0 <= route['trim']['requested_start_s'] < route['trim']['requested_end_s']:
        raise ValueError('Invalid route playback interval')
    checked = dict(bundle=str(bundle), manifest=manifest, route=route, dense_to_reference=transform,
                   model=model, recording_files=[])
    if not require_recording:
        return checked
    if not entry.get('recording'):
        raise ValueError('Recorded replay requires a recording; register it or use live mode')
    recording = relative_file(root, entry['recording'])
    metadata = yaml.safe_load((recording/'metadata.yaml').read_text())['rosbag2_bagfile_information']
    if metadata.get('storage_identifier') != 'sqlite3':
        raise ValueError('Recorded replay requires a ROS 2 SQLite3 bag')
    bags = metadata['relative_file_paths']
    if not bags or any(not relative_file(recording, name).is_file() for name in bags):
        raise ValueError('Recording is missing a rosbag storage file')
    for name in bags:
        wal = relative_file(recording, name+'-wal')
        if wal.exists() and wal.stat().st_size:
            raise ValueError('Finish/checkpoint the recording before scene registration')
    topics = {row['topic_metadata']['name']: row for row in metadata.get('topics_with_message_count', [])}
    for topic, kind in (('/decxin/left/image_raw', 'sensor_msgs/msg/Image'),
                        ('/decxin/right/image_raw', 'sensor_msgs/msg/Image'), ('/decxin/imu', 'sensor_msgs/msg/Imu')):
        if topic not in topics or topics[topic]['topic_metadata']['type'] != kind or topics[topic]['message_count'] <= 0:
            raise ValueError('Recording requires nonempty stereo Image and Imu topics: '+topic)
    checked['recording_files'] = bags
    return checked
