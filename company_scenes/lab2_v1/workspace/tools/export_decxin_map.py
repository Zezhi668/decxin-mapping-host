#!/usr/bin/env python3
"""Export native sparse map points to XYZ-only PCD by default (no colour).

The default export contains only x/y/z and needs no original bag or calibration.
Use --color to recover optional RGB from recorded images. An atlas has geometry
and feature observations, not colour images. Colour recovery matches keyframe
timestamps to the original bag and samples rectified RGB images. Neither the
source atlas nor the bag is modified.

Run without a map argument to enter paths interactively. Colour export needs
the original bag and the calibration used to create this map; these are found
from the saved run where possible, otherwise requested in a terminal.
"""
import argparse
from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import cv2
import numpy as np

from view_decxin_map import build_viewer

OBSERVATION_DTYPE = [('point_id', '<u8'), ('kf_id', '<u8'), ('timestamp', '<f8'),
                     ('u', '<f8'), ('v', '<f8'), ('octave', '<i4'), ('reprojection_error_px', '<f8')]


def sha256(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            result.update(chunk)
    return result.hexdigest()


def image_rgb(message):
    channels = {'bgr8': 3, 'rgb8': 3, 'bgra8': 4, 'rgba8': 4}.get(message.encoding)
    if channels is None:
        raise ValueError(f'Real colour needs an RGB/BGR bag image; found {message.encoding}')
    if message.step < message.width*channels:
        raise ValueError('Image row stride is smaller than its visible pixels')
    raw = np.frombuffer(message.data, np.uint8)
    if raw.size < message.height*message.step:
        raise ValueError('Truncated recorded colour image')
    image = raw[:message.height*message.step].reshape(message.height, message.step)
    image = image[:, :message.width*channels].reshape(message.height, message.width, channels)
    if message.encoding.startswith('bgr'):
        return image[:, :, [2, 1, 0]].copy()
    return image[:, :, :3].copy()


def match_frames(stamps, observations, tolerance_s=.000004):
    """Match shifted native keyframe times, refusing adjacent camera frames."""
    stamps = np.asarray(stamps, dtype=np.float64)
    if not len(stamps):
        raise ValueError('No recorded stereo image timestamps')
    queries = np.asarray(observations, dtype=np.float64)
    right = np.clip(np.searchsorted(stamps, queries), 0, len(stamps)-1)
    left = np.maximum(right-1, 0)
    nearest = np.where(abs(stamps[left]-queries) < abs(stamps[right]-queries), left, right)
    errors = abs(stamps[nearest]-queries)
    if np.any(errors > tolerance_s):
        raise ValueError(f'Keyframe timestamps do not match this bag/time shift: max mismatch {errors.max()*1000:.6f}ms')
    return nearest, errors


def write_pcd(output, xyz, rgb=None, overwrite=False):
    xyz = np.asarray(xyz, dtype='<f4')
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not len(xyz) or not np.isfinite(xyz).all():
        raise ValueError('PCD requires nonempty, finite Nx3 geometry')
    if rgb is not None:
        rgb = np.asarray(rgb, dtype=np.uint8)
        if rgb.shape != xyz.shape:
            raise ValueError('RGB colours must match XYZ points')
        packed = (np.uint32(0xFF000000) | (rgb[:, 0].astype('<u4') << 16) |
                  (rgb[:, 1].astype('<u4') << 8) | rgb[:, 2].astype('<u4'))
        # Keep the packed color as an integer throughout. Treating RGBA bits as
        # float can produce NaNs and makes alpha ambiguous to downstream readers.
        data = np.empty(len(xyz), dtype=[('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('rgba', '<u4')])
        for index, field in enumerate(('x', 'y', 'z')):
            data[field] = xyz[:, index]
        data['rgba'] = packed
    else:
        data = xyz
    fields = 'x y z rgba' if rgb is not None else 'x y z'
    count = 4 if rgb is not None else 3
    types = 'F F F U' if rgb is not None else 'F F F'
    header = ('# .PCD v0.7 - Point Cloud Data file format\nVERSION 0.7\n'
              f'FIELDS {fields}\nSIZE '+ ' '.join(['4']*count) + f'\nTYPE {types}' +
              '\nCOUNT '+ ' '.join(['1']*count) + f'\nWIDTH {len(data)}\nHEIGHT 1\n'
              f'VIEWPOINT 0 0 0 1 0 0 0\nPOINTS {len(data)}\nDATA binary\n')
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=output.parent, prefix='.decxin_pcd_', delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(header.encode('ascii'))
            stream.write(data.tobytes())
        # Publish a complete file atomically. Replacement requires --overwrite.
        if overwrite:
            os.replace(temporary, output)
        else:
            os.link(temporary, output)
    finally:
        if temporary:
            temporary.unlink(missing_ok=True)


def write_report(output, report, overwrite=False):
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', dir=output.parent, prefix='.decxin_report_', delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(report, stream, indent=2)
            stream.write('\n')
        if overwrite:
            os.replace(temporary, output)
        else:
            os.link(temporary, output)
    finally:
        if temporary:
            temporary.unlink(missing_ok=True)


def recover_colours(points, observations, bag_path, settings, max_observations, max_error):
    # These imports need a sourced ROS environment, but XYZ export does not.
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import Image
    from replay_decxin_bag import Bag

    storage = cv2.FileStorage(str(settings), cv2.FILE_STORAGE_READ)
    if not storage.isOpened():
        raise ValueError(f'Cannot open the settings actually used by this run: {settings}')
    try:
        size = (int(storage.getNode('Camera.width').real()), int(storage.getNode('Camera.height').real()))
        matrices = {key: storage.getNode('LEFT.'+key).mat() for key in ('K', 'D', 'R', 'P')}
        if any(value is None for value in matrices.values()):
            raise ValueError('Colour recovery requires LEFT.K/D/R/P rectification settings')
        maps = cv2.initUndistortRectifyMap(matrices['K'], matrices['D'], matrices['R'],
                                         matrices['P'][:, :3], size, cv2.CV_16SC2)
    finally:
        storage.release()
    valid_image = cv2.remap(np.ones((size[1], size[0]), np.float32), *maps, cv2.INTER_LINEAR)
    point_index = {int(point): index for index, point in enumerate(points['point_id'])}
    valid = np.isfinite(observations['reprojection_error_px']) & (observations['reprojection_error_px'] <= max_error)
    obs = observations[valid]
    order = np.lexsort((obs['kf_id'], obs['octave'], obs['reprojection_error_px'], obs['point_id']))
    per_frame = defaultdict(list)
    per_point = defaultdict(int)
    frame_times = {}
    for row in obs[order]:
        point = int(row['point_id'])
        if point not in point_index or per_point[point] >= max_observations:
            continue
        u, v = float(row['u']), float(row['v'])
        if not (0 <= u < size[0]-1 and 0 <= v < size[1]-1):
            continue
        frame = int(row['kf_id'])
        frame_times[frame] = float(row['timestamp'])
        per_frame[frame].append((point_index[point], u, v))
        per_point[point] += 1
    if not per_frame:
        raise ValueError('No suitable left-camera observations for colour recovery')
    frames = sorted(per_frame, key=frame_times.get)
    bag = Bag(bag_path, settings)
    samples = [[] for _ in points]
    frame_errors = np.array([])
    try:
        positions, frame_errors = match_frames([pair[0]/1e9 for pair in bag.pairs], [frame_times[k] for k in frames])
        for number, (frame, position) in enumerate(zip(frames, positions)):
            message = deserialize_message(bag.read(bag.pairs[position][1]), Image)
            if (message.width, message.height) != size:
                raise ValueError('Recorded image size differs from SLAM calibration')
            rectified = cv2.remap(image_rgb(message), *maps, cv2.INTER_LINEAR)
            selected = per_frame[frame]
            u = np.array([row[1] for row in selected], np.float32).reshape(-1, 1)
            v = np.array([row[2] for row in selected], np.float32).reshape(-1, 1)
            colours = cv2.remap(rectified, u, v, cv2.INTER_LINEAR).reshape(-1, 3)
            validity = cv2.remap(valid_image, u, v, cv2.INTER_LINEAR).reshape(-1)
            for row, colour, supported in zip(selected, colours, validity):
                if supported >= .999:
                    samples[row[0]].append(colour)
            if (number+1) % 100 == 0 or number+1 == len(frames):
                print(f'  Sampled colour from {number+1}/{len(frames)} keyframe images', flush=True)
        image_encoding = message.encoding
        shift = bag.shift_ns/1e9
    finally:
        bag.close()
    rgb = np.full((len(points), 3), 128, dtype=np.uint8)
    counts = np.array([len(values) for values in samples])
    for index in np.flatnonzero(counts):
        rgb[index] = np.rint(np.median(samples[index], axis=0)).astype(np.uint8)
    return rgb, {'colour_method': 'Median RGB of low-reprojection-error left-keyframe observations, sampled after original stereo rectification',
                 'coloured_points': int(np.count_nonzero(counts)), 'uncoloured_points': int(np.count_nonzero(counts == 0)),
                 'uncoloured_rgb': [128, 128, 128], 'keyframe_images_sampled': len(frames),
                 'colour_observations_used': int(counts.sum()), 'max_observations_per_point': max_observations,
                 'max_reprojection_error_px': max_error, 'max_timestamp_match_error_us': float(frame_errors.max()*1e6),
                 'image_encoding': image_encoding, 'camera_timeshift_s': shift,
                 'chromatic_points_channel_spread_over_10': int(np.count_nonzero(np.ptp(rgb, axis=1) > 10)),
                 'distinct_rgb_colours': int(len(np.unique(rgb, axis=0)))}


def positive_float(value):
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        raise argparse.ArgumentTypeError('must be finite and positive')
    return result


def prompt_path(label, default=None):
    """Accept a pasted path, including optional surrounding shell quotes."""
    while True:
        try:
            value = input(label + (f' [{default}]' if default is not None else '') + ': ').strip()
        except EOFError as error:
            raise ValueError('No path received. Run in a terminal, or supply the map path and any required '
                             '--bag, --settings and --output-dir arguments.') from error
        if not value and default is not None:
            return Path(default).expanduser().resolve()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ('"', "'"):
            value = value[1:-1]
        if value:
            return Path(value).expanduser().resolve()
        print('Please enter a path.', flush=True)


def colour_inputs(run, bag_override, settings_override, interactive):
    """Resolve original inputs before loading the atlas or creating an export."""
    manifest_path = run/'PlaybackInput.json'
    manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
    bag = bag_override or (Path(manifest['bag']) if manifest.get('bag') else None)
    bag = bag.expanduser().resolve() if bag is not None else None
    if bag is None or not (bag/'metadata.yaml').is_file():
        if bag_override is not None or not interactive:
            raise ValueError('Colour recovery needs an existing original ROS2 bag directory with metadata.yaml; '
                             'supply --bag /path/to/bag')
        print(f'Original bag not found for {run.name}.', flush=True)
        bag = prompt_path('Original ROS2 bag directory')
    if not (bag/'metadata.yaml').is_file():
        raise ValueError(f'ROS2 bag metadata not found: {bag}/metadata.yaml')
    settings = (settings_override or run/'replay_settings.yaml').expanduser().resolve()
    if not settings.is_file():
        if settings_override is not None or not interactive:
            raise ValueError('Colour recovery needs the calibration actually used for this map; '
                             'supply --settings /path/to/replay_settings.yaml')
        print(f'Saved calibration not found for {run.name}. Use the calibration used when creating this map.', flush=True)
        settings = prompt_path('Original SLAM settings YAML')
    if not settings.is_file() or settings.stat().st_size == 0:
        raise ValueError(f'Nonempty SLAM settings file not found: {settings}')
    return bag, settings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('map', type=Path, nargs='?', help='Saved .osa atlas, result directory, or comparison directory; omit to enter paths interactively')
    parser.add_argument('--output-dir', type=Path, help='Write PCD files here; default: result directory, or comparison/pcd')
    parser.add_argument('--bag', type=Path, help='Original ROS2 bag; default: recorded PlaybackInput.json path')
    parser.add_argument('--settings', type=Path, help='Settings actually used for this map; default: run/replay_settings.yaml')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--geometry-only', dest='geometry_only', action='store_true',
                      help='Export only x/y/z, without colour (default)')
    mode.add_argument('--color', '--colour', dest='geometry_only', action='store_false',
                      help='Opt in to RGB recovery from the original bag; writes an XYZ/RGBA PCD')
    parser.set_defaults(geometry_only=True)
    parser.add_argument('--overwrite', action='store_true', help='Replace existing exported PCD/JSON files; atlas and bag remain unchanged')
    parser.add_argument('--map-id', type=int, help='Retained map ID; default: largest map in each atlas')
    parser.add_argument('--max-observations', type=int, default=5, help='Maximum image observations per point (default: 5)')
    parser.add_argument('--max-reprojection-error', type=positive_float, default=3, help='Maximum observation reprojection error in pixels (default: 3)')
    args = parser.parse_args()
    if args.max_observations < 1 or (args.map_id is not None and args.map_id < 0):
        parser.error('--max-observations must be positive and --map-id must be nonnegative')
    interactive = args.map is None or sys.stdin.isatty()
    if args.map is None:
        print('Export a saved ORB-SLAM3 atlas to '+('XYZ PCD.' if args.geometry_only else 'coloured XYZ/RGBA PCD.'), flush=True)
        path = prompt_path('Map path (.osa file, result directory, or comparison directory)')
    else:
        path = args.map.expanduser().resolve()
    if not path.exists():
        parser.error(f'Map path not found: {path}')
    if path.suffix.lower() == '.pcd' and path.is_file():
        parser.error('Colour recovery needs the original .osa atlas and its feature observations. '
                     'To view an existing PCD, use view_slam_decxin_map.sh /path/to/map.pcd')
    comparison = path.is_dir() and (path/'comparison.json').is_file()
    if comparison:
        runs = [Path(value['result_directory']) for value in json.loads((path/'comparison.json').read_text())['runs'].values()]
    else:
        runs = [path if path.is_dir() else path.parent]
    output_directory = args.output_dir.expanduser().resolve() if args.output_dir else (path/'pcd' if comparison else runs[0])
    if args.map is None and args.output_dir is None:
        output_directory = prompt_path('Output directory (Enter keeps the default)', output_directory)
    targets = []
    for run in runs:
        atlas = run/'Map.osa' if comparison or path.is_dir() else path
        if not atlas.is_file():
            parser.error(f'Saved atlas not found: {atlas}')
        stem = run.name if comparison else atlas.stem
        if args.map_id is not None:
            stem += f'_map{args.map_id}'
        output = output_directory/(stem + ('_xyz.pcd' if args.geometry_only else '_color.pcd'))
        targets.append((run, atlas, output))
    while not args.overwrite and any(output.exists() or output.with_suffix('.json').exists() for _, _, output in targets):
        if args.map is not None or args.output_dir is not None:
            parser.error(f'Export already exists; use --overwrite to refresh it, or choose another --output-dir: {output_directory}')
        print('This directory already contains an export with the same name. Choose another output directory.', flush=True)
        output_directory = prompt_path('New output directory')
        targets = [(run, atlas, output_directory/output.name) for run, atlas, output in targets]
    resolved_targets = []
    for run, atlas, output in targets:
        bag, settings = (None, None) if args.geometry_only else colour_inputs(run, args.bag, args.settings, interactive)
        resolved_targets.append((run, atlas, output, bag, settings))
    root = Path(os.environ.get('ORB_SLAM3_ROOT', '/home/gkk/ORB_SLAM3')).resolve()
    binary = build_viewer(root)
    cv2.setNumThreads(1)
    for run, atlas, output, bag, settings in resolved_targets:
        print(f'Exporting {run.name}', flush=True)
        print(f'  Atlas: {atlas}\n  Output: {output}', flush=True)
        if bag is not None:
            print(f'  Bag: {bag}\n  Calibration: {settings}', flush=True)
        before = sha256(atlas)
        with tempfile.TemporaryDirectory(prefix='decxin_map_export_') as temporary:
            directory = Path(temporary)
            subprocess.run([str(binary), str(atlas), str(root/'Vocabulary/ORBvoc.txt'),
                            str(args.map_id if args.map_id is not None else -1), '1', '0', '', temporary], check=True)
            points = np.atleast_1d(np.genfromtxt(directory/'points.csv', delimiter=',', names=True,
                                                dtype=[('point_id', '<u8'), ('x', '<f4'), ('y', '<f4'), ('z', '<f4')]))
            xyz = np.column_stack([points[key] for key in ('x', 'y', 'z')])
            report = json.loads((directory/'map.json').read_text())
            rgb = None
            if not args.geometry_only:
                obs = np.atleast_1d(np.genfromtxt(directory/'observations.csv', delimiter=',', names=True, dtype=OBSERVATION_DTYPE))
                rgb, colour_report = recover_colours(points, obs, bag, settings, args.max_observations, args.max_reprojection_error)
                report.update(colour_report, bag=str(bag), settings=str(settings), settings_sha256=sha256(settings))
            if sha256(atlas) != before:
                raise RuntimeError('Source atlas changed during export')
            write_pcd(output, xyz, rgb, overwrite=args.overwrite)
            report.update(atlas=str(atlas), atlas_sha256=before, output=str(output), format='PCD 0.7 binary',
                          fields=['x', 'y', 'z', 'rgba'] if rgb is not None else ['x', 'y', 'z'],
                          pcd_field_types=['F', 'F', 'F', 'U'] if rgb is not None else ['F', 'F', 'F'],
                          colour_included=rgb is not None,
                          coordinates='Original optimized native map coordinates in metres; no transform applied',
                          map_type='Sparse ORB feature map; not dense stereo reconstruction',
                          source_atlas_unchanged=True,
                          caveats=['Geometry, including any drift and post-loss points, is preserved.',
                                   'Independent maps have independent coordinate frames; this export selects one map.'])
            if rgb is not None:
                report.update(pcd_colour_encoding='uint32 rgba = 0xAARRGGBB', alpha=255,
                              pcd_field_types=['F', 'F', 'F', 'U'])
                report['caveats'][:0] = ['RGB is recovered from recorded feature pixels and is approximate.',
                                        'Map points without a suitable colour observation remain grey.']
            write_report(output.with_suffix('.json'), report, overwrite=args.overwrite)
            print(f'  Saved {len(xyz)} points: {output}', flush=True)
            if rgb is not None:
                print(f"  RGB coverage: {report['coloured_points']}/{len(xyz)} points; {report['distinct_rgb_colours']} colours", flush=True)
                print('  PCD colour encoding: uint32 RGBA, alpha=255 (opaque). Select RGB/RGBA colours in your viewer.', flush=True)
                print(f'  View the coloured PCD: bash {Path(__file__).resolve().parents[1]/"view_slam_decxin_map.sh"} "{output}"', flush=True)
            else:
                print('  PCD fields: x y z only; no RGB/RGBA colour field.', flush=True)
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (ValueError, RuntimeError, OSError, subprocess.CalledProcessError) as error:
        print(f'Export failed: {error}', file=sys.stderr)
        sys.exit(1)
