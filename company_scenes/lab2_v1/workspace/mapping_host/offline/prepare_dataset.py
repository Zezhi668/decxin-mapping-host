#!/usr/bin/env python3
"""Select final ORB keyframes and export fixed-pose Nerfstudio/COLMAP datasets.

Selection and finalization are separate so GPU depth inference can run between
them. No SfM, pose optimization, world rotation, or scale normalization occurs.
"""
from __future__ import annotations

import argparse
import bisect
import csv
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import shutil

import cv2
import numpy as np

from geometry import CV_FROM_GL, backproject, depth_normals, multiview_filter, overlap_neighbors, quaternion_matrix, right_camera


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def save_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value, indent=2)+'\n')
    temp.replace(path)


def select(args):
    dataset, native, output = [p.resolve() for p in (args.dataset, args.native_run, args.output)]
    if output.exists():
        raise ValueError('Output must be new; use a separate experiment directory')
    status = json.loads((native/'RunStatus.json').read_text())
    maps = json.loads((native/'NativeMaps.json').read_text())['maps']
    if len(maps) != 1 or not maps[0]['imu_initialized'] or not status['stereo_inertial']:
        raise ValueError('Require one final IMU-initialized ORB reference map')
    if sha256(native/'InputManifest.json') != sha256(dataset/'export_manifest.json'):
        raise ValueError('Dataset and native atlas have different input manifests')
    camera = cv2.FileStorage(str(dataset/'orbslam3.yaml'), cv2.FILE_STORAGE_READ)
    K = np.array([[camera.getNode('Camera1.fx').real(), 0, camera.getNode('Camera1.cx').real()],
                  [0, camera.getNode('Camera1.fy').real(), camera.getNode('Camera1.cy').real()], [0, 0, 1]])
    width, height = [int(camera.getNode('Camera.'+key).real()) for key in ('width', 'height')]
    baseline = camera.getNode('Stereo.b').real()
    camera.release()
    if baseline <= 0 or width <= 0 or height <= 0 or not np.isfinite(K).all():
        raise ValueError('Invalid rectified camera calibration')
    with (dataset/'stereo.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    stamps = [int(r['stamp_ns']) for r in rows]
    stem = f'map_{maps[0]["map_id"]}_{maps[0]["init_kf_id"]}'
    trajectory = native/(stem+'_KeyFrameTrajectory.txt')
    frames = []
    for line in trajectory.read_text().splitlines():
        values = line.split()
        if len(values) != 8:
            raise ValueError('Malformed keyframe pose')
        stamp = int(Decimal(values[0])*Decimal(10**9))
        where = bisect.bisect_left(stamps, stamp)
        matches = [i for i in (where-1, where) if 0 <= i < len(rows)]
        index = min(matches, key=lambda i: abs(stamps[i]-stamp))
        if abs(stamps[index]-stamp) > 2000:
            raise ValueError('Native keyframe does not match a stereo exposure')
        seconds = (stamps[index]-stamps[0])*1e-9
        if not args.start_seconds <= seconds <= args.end_seconds:
            continue
        pose = np.eye(4)
        pose[:3, :3] = quaternion_matrix([float(v) for v in values[4:]])
        pose[:3, 3] = [float(v) for v in values[1:4]]
        if not np.isfinite(pose).all():
            raise ValueError('Nonfinite native pose')
        frames.append({'stamp_ns': stamps[index], 'seconds': seconds,
                       'left': str(dataset/rows[index]['left']), 'right': str(dataset/rows[index]['right']),
                       'Twc_cv': pose.tolist()})
    if args.max_keyframes and len(frames) > args.max_keyframes:
        indices = np.unique(np.linspace(0, len(frames)-1, args.max_keyframes).round().astype(int))
        frames = [frames[i] for i in indices]
    if len(frames) < 4:
        raise ValueError('Need at least four final keyframes')
    for i, frame in enumerate(frames):
        frame['id'] = f'{i:06d}'
    output.mkdir(parents=True)
    for name in ('raw_depth', 'depths', 'normals', 'images', 'previews'):
        (output/name).mkdir()
    shutil.copyfile(trajectory, output/'InputKeyFrameTrajectory.txt')
    shutil.copyfile(dataset/'orbslam3.yaml', output/'camera.yaml')
    manifest = {'version': 1, 'native_run': str(native), 'dataset': str(dataset),
                'native_frame': f'reference_map_{maps[0]["map_id"]}_{maps[0]["init_kf_id"]}',
                'atlas_sha256': sha256(native/'Map.osa'), 'trajectory_sha256': sha256(trajectory),
                'calibration_sha256': sha256(dataset/'orbslam3.yaml'),
                'input_manifest_sha256': sha256(native/'InputManifest.json'),
                'K': K.tolist(), 'width': width, 'height': height, 'baseline_m': baseline,
                'pose_convention': 'T_native_rectified_left_optical', 'world_transform': np.eye(4).tolist(),
                'frames': frames, 'selected_keyframes': len(frames), 'reference_keyframes': maps[0]['keyframes']}
    save_json(output/'selection.json', manifest)
    print(json.dumps({k: v for k, v in manifest.items() if k != 'frames'}, indent=2))


def write_ply(path, xyz, rgb):
    values = np.empty(len(xyz), dtype=[('x', '<f4'), ('y', '<f4'), ('z', '<f4'),
                                      ('red', 'u1'), ('green', 'u1'), ('blue', 'u1')])
    for j, name in enumerate(('x', 'y', 'z')):
        values[name] = xyz[:, j]
    for j, name in enumerate(('red', 'green', 'blue')):
        values[name] = rgb[:, j]
    with Path(path).open('wb') as f:
        f.write(('ply\nformat binary_little_endian 1.0\nelement vertex '+str(len(xyz))+
                 '\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\n'
                 'property uchar green\nproperty uchar blue\nend_header\n').encode())
        f.write(values.tobytes())


def finalize(args):
    output = args.output.resolve()
    if (args.minimum_support < 1 or args.minimum_baseline <= 0 or args.seed_stride < 1
            or args.max_seed_points < 100 or args.voxel_size <= 0 or args.eval_every < 2):
        raise ValueError('Invalid filtering, sampling or holdout settings')
    if (output/'transforms.json').exists():
        raise ValueError('Final dataset already exists')
    selection = json.loads((output/'selection.json').read_text())
    if not (output/'DepthStatus.json').is_file():
        raise ValueError('Depth inference has not completed')
    depth_status = json.loads((output/'DepthStatus.json').read_text())
    if depth_status['selection_sha256'] != sha256(output/'selection.json'):
        raise ValueError('Depth cache belongs to another selection')
    K = np.asarray(selection['K'])
    selected = selection['frames']
    poses = [np.asarray(f['Twc_cv']) for f in selected]
    neighbor_policy = getattr(args, 'neighbor_policy', 'adjacent')
    if neighbor_policy not in ('adjacent', 'pose-overlap'):
        raise ValueError('Unknown temporal neighbor policy')
    neighbor_limit = getattr(args, 'maximum_neighbors', 6)
    neighbor_baseline = getattr(args, 'maximum_neighbor_baseline', 1.5)
    neighbor_angle = getattr(args, 'maximum_neighbor_angle', 60.)
    neighbor_overlap = getattr(args, 'minimum_neighbor_overlap', .4)
    stereo_poses = {'left': poses, 'right': [right_camera(p, selection['baseline_m']) for p in poses]}
    frames, train, val, points, colors, stats = [], [], [], [], [], []
    # Entire stereo pairs are held out together. They are excluded from seed fusion.
    heldout = set(range(4, len(selected), args.eval_every))
    if not heldout:
        heldout = {len(selected)//2}
    for i, frame in enumerate(selected):
        for side in ('left', 'right'):
            name = frame['id']+'_'+side
            source = Path(frame[side])
            target = output/'images'/(name+'.png')
            target.symlink_to(source)
            pose = stereo_poses[side][i]
            depth = np.load(output/'raw_depth'/(name+'.npy'))
            neighbors = []
            if neighbor_policy == 'pose-overlap':
                neighbor_indices = overlap_neighbors(depth, pose, stereo_poses[side], i, K,
                    excluded=heldout if i not in heldout else (), minimum_baseline=args.minimum_baseline,
                    maximum_baseline=neighbor_baseline, maximum_angle_degrees=neighbor_angle,
                    minimum_overlap=neighbor_overlap, maximum_neighbors=neighbor_limit)
            else:
                neighbor_indices = (i-2, i-1, i+1, i+2)
            used_neighbors = []
            for j in neighbor_indices:
                if j < 0 or j >= len(selected) or j == i or (i not in heldout and j in heldout):
                    continue
                other_pose = stereo_poses[side][j]
                if np.linalg.norm(other_pose[:3, 3]-pose[:3, 3]) < args.minimum_baseline:
                    continue
                neighbors.append((np.load(output/'raw_depth'/(selected[j]['id']+'_'+side+'.npy')), other_pose))
                used_neighbors.append(j)
            filtered, support = multiview_filter(depth, pose, neighbors, K, args.minimum_support)
            normals, normal_valid = depth_normals(filtered, K)
            np.save(output/'depths'/(name+'.npy'), filtered)
            np.save(output/'normals'/(name+'.npy'), normals)
            if i % 50 == 0:
                preview = cv2.applyColorMap(np.uint8(np.clip(filtered/args.preview_far, 0, 1)*255), cv2.COLORMAP_TURBO)
                preview[filtered == 0] = 0
                cv2.imwrite(str(output/'previews'/(name+'_depth.png')), preview)
            item = {'file_path': 'images/'+name+'.png', 'depth_file_path': 'depths/'+name+'.npy',
                    'normal_file_path': 'normals/'+name+'.npy', 'transform_matrix': (pose @ CV_FROM_GL).tolist(),
                    'timestamp_ns': frame['stamp_ns'], 'stereo_side': side}
            frames.append(item)
            (val if i in heldout else train).append(item['file_path'])
            stats.append({'frame': name, 'split': 'val' if i in heldout else 'train',
                          'stereo_valid_fraction': float(np.mean(depth > 0)),
                          'multiview_valid_fraction': float(np.mean(filtered > 0)),
                          'normal_valid_fraction': float(np.mean(normal_valid)),
                          'support_neighbor_indices': used_neighbors})
            if i not in heldout:
                mask = normal_valid.copy()
                # A regular image grid avoids densifying highly redundant depth pixels.
                y, x = np.indices(mask.shape)
                mask &= (y % args.seed_stride == 0) & (x % args.seed_stride == 0)
                xyz = backproject(filtered, K)[mask]
                xyz = xyz @ pose[:3, :3].T + pose[:3, 3]
                rgb = cv2.cvtColor(cv2.imread(str(source)), cv2.COLOR_BGR2RGB)[mask]
                points.append(xyz)
                colors.append(rgb)
    xyz, rgb = np.concatenate(points), np.concatenate(colors)
    if len(xyz) < 100:
        raise ValueError('Too few independently supported seed points; inspect depth/poses')
    voxels = np.floor(xyz/args.voxel_size).astype(np.int64)
    _, indices = np.unique(voxels, axis=0, return_index=True)
    if len(indices) > args.max_seed_points:
        indices = np.random.default_rng(73).choice(indices, args.max_seed_points, replace=False)
    xyz, rgb = xyz[indices], rgb[indices]
    write_ply(output/'seed_points.ply', xyz, rgb)
    extent = float(np.max(np.abs(xyz)))+1
    meta = {'camera_model': 'OPENCV', 'fl_x': K[0, 0], 'fl_y': K[1, 1],
            'cx': K[0, 2], 'cy': K[1, 2], 'w': selection['width'], 'h': selection['height'],
            'k1': 0., 'k2': 0., 'p1': 0., 'p2': 0., 'orientation_override': 'none',
            'applied_transform': np.eye(4)[:3].tolist(), 'applied_scale': 1.,
            'ply_file_path': 'seed_points.ply', 'frames': frames,
            'train_filenames': train, 'val_filenames': val, 'test_filenames': val}
    # Standard COLMAP text camera/pose export. Depth-derived seeds are explicitly
    # untracked; we do not invent ORB feature observations or run independent SfM.
    colmap = output/'colmap/sparse/0'
    colmap.mkdir(parents=True)
    (colmap/'cameras.txt').write_text('1 PINHOLE '+str(selection['width'])+' '+str(selection['height'])+
                                    ' '+' '.join(str(v) for v in (K[0, 0], K[1, 1], K[0, 2], K[1, 2]))+'\n')
    from scipy.spatial.transform import Rotation
    with (colmap/'images.txt').open('w') as f:
        for index, frame in enumerate(frames, 1):
            Tcw = np.linalg.inv(np.asarray(frame['transform_matrix']) @ CV_FROM_GL)
            q = Rotation.from_matrix(Tcw[:3, :3]).as_quat()
            f.write(str(index)+' '+' '.join(str(v) for v in [q[3], *q[:3], *Tcw[:3, 3]])+
                    ' 1 '+Path(frame['file_path']).name+'\n\n')
    with (colmap/'points3D.txt').open('w') as f:
        for index, (p, c) in enumerate(zip(xyz, rgb), 1):
            f.write(str(index)+' '+' '.join(map(str, [*p, *c, 0.]))+'\n')
    report = {'selection_sha256': sha256(output/'selection.json'), 'seed_points': len(xyz),
              'scene_scale': extent, 'train_views': len(train), 'heldout_views': len(val),
              'depth_unit_scale_factor': 1., 'scale': 1., 'world_transform': np.eye(4).tolist(),
              'seed_source': 'multiview-validated stereo depth in frozen ORB coordinates; heldout views excluded',
              'minimum_support': args.minimum_support, 'neighbor_policy': neighbor_policy,
              'neighbor_settings': {'minimum_baseline_m': args.minimum_baseline,
                  'maximum_neighbors': neighbor_limit if neighbor_policy == 'pose-overlap' else 4,
                  'maximum_baseline_m': neighbor_baseline if neighbor_policy == 'pose-overlap' else None,
                  'maximum_angle_degrees': neighbor_angle if neighbor_policy == 'pose-overlap' else None,
                  'minimum_projected_overlap': neighbor_overlap if neighbor_policy == 'pose-overlap' else None},
              'frames': stats}
    save_json(output/'DatasetReview.json', report)
    save_json(output/'transforms.json', meta)
    print(json.dumps({k: v for k, v in report.items() if k != 'frames'}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='stage', required=True)
    s = sub.add_parser('select')
    s.add_argument('dataset', type=Path)
    s.add_argument('native_run', type=Path)
    s.add_argument('output', type=Path)
    s.add_argument('--start-seconds', type=float, default=0)
    s.add_argument('--end-seconds', type=float, default=float('inf'))
    s.add_argument('--max-keyframes', type=int, default=0)
    f = sub.add_parser('finalize')
    f.add_argument('output', type=Path)
    f.add_argument('--minimum-support', type=int, default=1)
    f.add_argument('--minimum-baseline', type=float, default=.025)
    f.add_argument('--neighbor-policy', choices=('adjacent', 'pose-overlap'), default='adjacent')
    f.add_argument('--maximum-neighbors', type=int, default=6)
    f.add_argument('--maximum-neighbor-baseline', type=float, default=1.5)
    f.add_argument('--maximum-neighbor-angle', type=float, default=60.)
    f.add_argument('--minimum-neighbor-overlap', type=float, default=.4)
    f.add_argument('--seed-stride', type=int, default=8)
    f.add_argument('--max-seed-points', type=int, default=150000)
    f.add_argument('--voxel-size', type=float, default=.025)
    f.add_argument('--eval-every', type=int, default=10)
    f.add_argument('--preview-far', type=float, default=10.)
    args = parser.parse_args()
    (select if args.stage == 'select' else finalize)(args)


if __name__ == '__main__':
    main()
