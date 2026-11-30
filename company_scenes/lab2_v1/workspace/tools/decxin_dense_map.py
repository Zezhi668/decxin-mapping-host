#!/usr/bin/env python3
"""Export optimized SI stereo keyframes, then fuse metric depth on an offline host.

ROS is needed only for `export`. `fuse` needs Open3D and accepts GPU-generated
pixel disparities or an OpenCV SGBM baseline. Input bags and atlases are read-only.
"""
import argparse
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def load_trajectory(path):
    """TUM camera-to-world poses in ONE SI map, without reanchoring the origin."""
    stamps, poses = [], []
    for line in Path(path).read_text().splitlines():
        if not line.strip() or line.lstrip().startswith('#'):
            continue
        fields = line.split()
        if len(fields) != 8:
            raise ValueError('Expected TUM timestamp tx ty tz qx qy qz qw')
        stamp = int(Decimal(fields[0]) * 1_000_000_000)
        values = np.array([float(v) for v in fields[1:]])
        if not np.isfinite(values).all():
            raise ValueError('Trajectory contains nonfinite values')
        q = values[3:]
        norm = np.linalg.norm(q)
        if abs(norm - 1) > .001:
            raise ValueError('Trajectory quaternion must have unit norm')
        x, y, z, w = q / norm
        T = np.eye(4)
        T[:3, :3] = [[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]]
        T[:3, 3] = values[:3]
        stamps.append(stamp)
        poses.append(T)
    if not stamps or any(b <= a for a, b in zip(stamps, stamps[1:])):
        raise ValueError('Trajectory must be nonempty with strictly increasing timestamps')
    return np.array(stamps, dtype=np.int64), np.array(poses)


def match_stamps(available, requested, tolerance_ns=2000):
    available = np.asarray(available, dtype=np.int64)
    requested = np.asarray(requested, dtype=np.int64)
    if not len(available) or np.any(np.diff(available) <= 0):
        raise ValueError('Stereo timestamps must be nonempty and increasing')
    right = np.clip(np.searchsorted(available, requested), 0, len(available)-1)
    left = np.maximum(0, right-1)
    indices = np.where(abs(available[left]-requested) < abs(available[right]-requested), left, right)
    errors = abs(available[indices]-requested)
    if np.any(errors > tolerance_ns):
        raise ValueError(f'Trajectory does not match bag/clock; maximum error {errors.max()} ns')
    if len(np.unique(indices)) != len(indices):
        raise ValueError('Multiple poses matched the same stereo exposure')
    return indices, errors


def calibration(path):
    storage = cv2.FileStorage(str(path), cv2.FILE_STORAGE_READ)
    try:
        if not storage.isOpened():
            raise ValueError('Cannot open calibration')
        size = tuple(int(storage.getNode('Camera.'+key).real()) for key in ('width', 'height'))
        if min(size) <= 0:
            raise ValueError('Invalid calibrated image size')
        cameras = [{k: storage.getNode(side+'.'+k).mat() for k in ('K', 'D', 'R', 'P')}
                   for side in ('LEFT', 'RIGHT')]
        if any(v is None or not np.isfinite(v).all() for c in cameras for v in c.values()):
            raise ValueError('Require finite LEFT/RIGHT K, D, R and P')
        pl, pr = (c['P'] for c in cameras)
        if pl.shape != (3, 4) or pr.shape != (3, 4):
            raise ValueError('Stereo projection matrices must be 3x4')
        if not (np.allclose(pl[0, 0], pr[0, 0]) and np.allclose(pl[1], pr[1])
                and np.allclose(pl[2], [0, 0, 1, 0]) and np.allclose(pl[2], pr[2])
                and np.allclose(pl[:, 3], 0) and pl[0, 0] > 0 and pl[1, 1] > 0):
            raise ValueError('Require horizontal rectified stereo with left optical origin')
        bf = float(-pr[0, 3])
        if bf <= 0 or not np.isclose(bf, storage.getNode('Camera.bf').real(), rtol=1e-5):
            raise ValueError('Calibrated Camera.bf disagrees with stereo projection')
        maps = [cv2.initUndistortRectifyMap(c['K'], c['D'], c['R'], c['P'][:, :3], size, cv2.CV_32FC1)
                for c in cameras]
        masks = [cv2.remap(np.ones(size[::-1], np.float32), *m, cv2.INTER_LINEAR) > .999 for m in maps]
        return {'width': size[0], 'height': size[1], 'K': pl[:, :3].tolist(),
                'bf': bf, 'baseline_m': bf/pl[0, 0], 'cx_difference': float(pl[0, 2]-pr[0, 2]),
                'camera_timeshift_s': storage.getNode('Camera.timeshift').real()}, maps, masks
    finally:
        storage.release()


def image_rgb(message):
    channels = {'bgr8': 3, 'rgb8': 3, 'mono8': 1}.get(message.encoding)
    if channels is None or message.step < message.width * channels:
        raise ValueError('Expected mono8, bgr8 or rgb8 with valid row stride')
    raw = np.frombuffer(message.data, np.uint8)
    if raw.size < message.height * message.step:
        raise ValueError('Truncated image')
    pixels = raw[:message.height * message.step].reshape(message.height, message.step)
    pixels = pixels[:, :message.width * channels].reshape(message.height, message.width, channels)
    if channels == 1:
        return np.repeat(pixels, 3, axis=2)
    return pixels[:, :, ::-1].copy() if message.encoding == 'bgr8' else pixels.copy()


def metric_depth(disparity, camera, left_valid, right_valid, min_depth, max_depth):
    """Disparity is u_left-u_right in FULL-RESOLUTION pixels; depth is optical Z."""
    d = np.asarray(disparity, dtype=np.float32)
    shape = (camera['height'], camera['width'])
    if d.shape != shape:
        raise ValueError(f'Disparity shape {d.shape} differs from rectified images {shape}')
    valid = np.isfinite(d) & (d > 0) & left_valid
    u, v = np.meshgrid(np.arange(shape[1], dtype=np.float32), np.arange(shape[0], dtype=np.float32))
    right_u = u - np.where(np.isfinite(d), d, 0)
    support = cv2.remap(right_valid.astype(np.float32), right_u, v, cv2.INTER_LINEAR)
    valid &= (right_u >= 0) & (right_u <= shape[1]-1) & (support > .999)
    denominator = d - camera['cx_difference']
    valid &= denominator > 0
    z = np.zeros(shape, np.float32)
    np.divide(camera['bf'], denominator, out=z, where=valid)
    valid &= np.isfinite(z) & (z >= min_depth) & (z <= max_depth)
    z[~valid] = 0
    return z


def export(args):
    # Keep ROS out of GPU/Open3D environments. Use the existing read-only indexer.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'orb_slam3_si/scripts'))
    from bag_reader import Bag
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import Image
    bag_path = args.bag.resolve()
    settings = (args.settings or bag_path/'decxin/decxin_slam.yaml').resolve()
    camera, maps, masks = calibration(settings)
    stamps, poses = load_trajectory(args.trajectory)
    bag = Bag(bag_path, settings)
    try:
        available = [p[0] - (bag.shift_ns if args.trajectory_clock == 'raw' else 0) for p in bag.pairs]
        indices, errors = match_stamps(available, stamps)
        selected = list(range(0, len(stamps), args.stride))
        if args.limit:
            selected = selected[:args.limit]
        manifest = {'version': 1, 'frame_id': args.frame_id, 'camera': camera,
                    'pose_convention': 'T_world_rectified_left_optical',
                    'trajectory_clock': args.trajectory_clock,
                    'bag': str(bag_path), 'bag_report': bag.report,
                    'recording_first_covered_exposure_shifted_ns': int(bag.pairs[0][0]),
                    'settings_sha256': digest(settings), 'trajectory_sha256': digest(args.trajectory),
                    'atlas_sha256': digest(args.atlas), 'atlas_source': str(args.atlas.resolve()),
                    'max_timestamp_error_ns': int(errors.max()), 'frames': []}
        args.output.mkdir(parents=True, exist_ok=False)
        for side, mask in zip(('left', 'right'), masks):
            (args.output/side).mkdir()
            if not cv2.imwrite(str(args.output/(side+'_valid.png')), mask.astype(np.uint8)*255):
                raise OSError('Cannot write rectification support mask')
        for count, row in enumerate(selected):
            shifted, lref, rref = bag.pairs[indices[row]]
            key = f'{shifted-bag.shift_ns}'
            for side, reference, rectification in zip(('left', 'right'), (lref, rref), maps):
                message = deserialize_message(bag.read(reference), Image)
                if (message.width, message.height) != (camera['width'], camera['height']):
                    raise ValueError('Image size changed inside bag')
                rgb = cv2.remap(image_rgb(message), *rectification, cv2.INTER_LINEAR)
                if not cv2.imwrite(str(args.output/side/(key+'.png')), rgb[:, :, ::-1]):
                    raise OSError('Cannot write rectified PNG')
            manifest['frames'].append({'key': key, 'raw_stamp_ns': shifted-bag.shift_ns,
                                       'trajectory_stamp_ns': int(stamps[row]), 'T_world_camera': poses[row].tolist()})
            if (count+1) % 50 == 0:
                print(f'Exported {count+1}/{len(selected)} pairs', flush=True)
        (args.output/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
        print(f'Exported {len(selected)} optimized keyframes to {args.output}', flush=True)
    finally:
        bag.close()


def sgbm(left, right, disparities):
    left, right = (cv2.cvtColor(im, cv2.COLOR_RGB2GRAY) for im in (left, right))
    options = dict(numDisparities=disparities, blockSize=5, P1=8*25, P2=32*25,
                   uniquenessRatio=10, speckleWindowSize=100, speckleRange=2,
                   disp12MaxDiff=1, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    dl = cv2.StereoSGBM_create(minDisparity=0, **options).compute(left, right).astype(np.float32)/16
    dr = cv2.StereoSGBM_create(minDisparity=-disparities, **options).compute(right, left).astype(np.float32)/16
    u, v = np.meshgrid(np.arange(dl.shape[1], dtype=np.float32), np.arange(dl.shape[0], dtype=np.float32))
    matched = cv2.remap(dr, u-dl, v, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT,
                       borderValue=-disparities-1)
    dl[(dl <= 0) | (matched <= -disparities) | (abs(dl+matched) > 1)] = 0
    return dl


def fuse(args):
    import open3d as o3d
    manifest = json.loads((args.dataset/'manifest.json').read_text())
    if manifest.get('version') != 1 or manifest.get('pose_convention') != 'T_world_rectified_left_optical':
        raise ValueError('Unsupported dataset/pose convention')
    camera = manifest['camera']
    K = np.array(camera['K'])
    intrinsic = o3d.camera.PinholeCameraIntrinsic(camera['width'], camera['height'],
                                               K[0, 0], K[1, 1], K[0, 2], K[1, 2])
    masks = [cv2.imread(str(args.dataset/(side+'_valid.png')), cv2.IMREAD_GRAYSCALE)
             for side in ('left', 'right')]
    if any(m is None or m.shape != (camera['height'], camera['width']) for m in masks):
        raise ValueError('Missing or malformed rectification masks')
    masks = [m > 0 for m in masks]
    if args.disparities is not None:
        report = json.loads((args.disparities/'disparity_manifest.json').read_text())
        if report['dataset_manifest_sha256'] != digest(args.dataset/'manifest.json'):
            raise ValueError('Disparities belong to a different dataset manifest')
        for frame in manifest['frames']:
            if not (args.disparities/(frame['key']+'.npy')).is_file():
                raise ValueError(f'Missing disparity for {frame["key"]}')
    volume = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=args.voxel_size, sdf_trunc=args.voxel_size*5,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8)
    args.output.mkdir(parents=True, exist_ok=False)
    counts = []
    for index, frame in enumerate(manifest['frames']):
        key = frame['key']
        images = [cv2.imread(str(args.dataset/side/(key+'.png'))) for side in ('left', 'right')]
        if any(im is None for im in images):
            raise ValueError(f'Missing stereo images for {key}')
        left, right = [cv2.cvtColor(im, cv2.COLOR_BGR2RGB) for im in images]
        d = (np.load(args.disparities/(key+'.npy'), allow_pickle=False) if args.disparities else
             sgbm(left, right, args.num_disparities))
        depth = metric_depth(d, camera, *masks, args.min_depth, args.max_depth)
        counts.append(int(np.count_nonzero(depth)))
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(np.ascontiguousarray(left)), o3d.geometry.Image(depth),
            depth_scale=1., depth_trunc=args.max_depth, convert_rgb_to_intensity=False)
        # Open3D expects world-to-camera, whereas SI exports camera-to-world.
        volume.integrate(rgbd, intrinsic, np.linalg.inv(np.array(frame['T_world_camera'])))
        if (index+1) % 25 == 0:
            print(f'Integrated {index+1}/{len(manifest["frames"])} pairs', flush=True)
    cloud = volume.extract_point_cloud()
    if not len(cloud.points):
        raise ValueError('No TSDF surface recovered; check disparity, depth limits and poses')
    if not o3d.io.write_point_cloud(str(args.output/'dense.pcd'), cloud):
        raise OSError('Failed to save dense PCD')
    preview = cloud.voxel_down_sample(args.preview_voxel)
    if not o3d.io.write_point_cloud(str(args.output/'preview.ply'), preview):
        raise OSError('Failed to save preview')
    result = {'frame_id': manifest['frame_id'], 'atlas_sha256': manifest['atlas_sha256'],
              'dataset_manifest_sha256': digest(args.dataset/'manifest.json'),
              'backend': 'external_disparity' if args.disparities else 'opencv_sgbm_lr_check',
              'fusion': 'Open3D CPU ScalableTSDFVolume', 'voxel_m': args.voxel_size,
              'min_depth_m': args.min_depth, 'max_depth_m': args.max_depth,
              'frames': len(counts), 'valid_pixels_per_frame': counts,
              'dense_points': len(cloud.points), 'preview_points': len(preview.points),
              'georeferenced': False}
    (args.output/'dense_manifest.json').write_text(json.dumps(result, indent=2)+'\n')
    print(f'Wrote {len(cloud.points)} dense points in frame {manifest["frame_id"]}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    exp = sub.add_parser('export', help='Export one final SI map trajectory and rectified stereo pairs')
    exp.add_argument('bag', type=Path)
    exp.add_argument('--trajectory', type=Path, required=True, help='Final per-map SI keyframe TUM file')
    exp.add_argument('--atlas', type=Path, required=True, help='Matching final SI native atlas, for provenance')
    exp.add_argument('--frame-id', required=True, help='Exact coordinate frame of the chosen trajectory')
    exp.add_argument('--trajectory-clock', choices=('shifted', 'raw'), default='shifted')
    exp.add_argument('--settings', type=Path)
    exp.add_argument('--stride', type=int, default=1)
    exp.add_argument('--limit', type=int)
    exp.add_argument('--output', type=Path, required=True)
    fusion = sub.add_parser('fuse', help='Offline metric TSDF; no ROS imports')
    fusion.add_argument('dataset', type=Path)
    fusion.add_argument('--disparities', type=Path, help='Full-resolution floating pixel disparities; otherwise SGBM')
    fusion.add_argument('--num-disparities', type=int, default=128)
    fusion.add_argument('--min-depth', type=float, default=.3)
    fusion.add_argument('--max-depth', type=float, default=5.)
    fusion.add_argument('--voxel-size', type=float, default=.03)
    fusion.add_argument('--preview-voxel', type=float, default=.10)
    fusion.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'export':
        if args.stride <= 0 or (args.limit is not None and args.limit <= 0):
            parser.error('stride and limit must be positive')
        export(args)
    else:
        values = [args.min_depth, args.max_depth, args.voxel_size, args.preview_voxel]
        if not np.isfinite(values).all() or min(values) <= 0 or args.min_depth >= args.max_depth:
            parser.error('Require finite positive limits and min-depth < max-depth')
        if args.num_disparities <= 0 or args.num_disparities % 16:
            parser.error('num-disparities must be a positive multiple of 16')
        fuse(args)


if __name__ == '__main__':
    main()
