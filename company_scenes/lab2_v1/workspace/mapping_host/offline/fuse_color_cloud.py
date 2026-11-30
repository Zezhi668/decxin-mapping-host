#!/usr/bin/env python3
"""Fuse calibrated stereo depth and RGB into a native-frame colored surface cloud.

Uses recorded depth observations, not interpolation of sparse ORB landmarks.
The native atlas, camera poses, world orientation and metric scale stay fixed.
"""
import argparse
import json
from pathlib import Path
import shutil
import time

import cv2
import numpy as np

from geometry import CV_FROM_GL
from prepare_dataset import sha256, save_json, write_ply


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('dataset', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--voxel', type=float, default=.02)
    p.add_argument('--max-depth', type=float, default=6.)
    p.add_argument('--mesh', action='store_true')
    a = p.parse_args()
    if not .005 <= a.voxel <= .1 or not .5 <= a.max_depth <= 10:
        p.error('Require voxel size 0.005..0.1 m and maximum depth 0.5..10 m')
    data, out = a.dataset.resolve(), a.output.resolve()
    if out.exists():
        raise ValueError('Choose a new fusion output directory')
    selection = json.loads((data/'selection.json').read_text())
    meta = json.loads((data/'transforms.json').read_text())
    native = Path(selection['native_run'])
    if (sha256(native/'Map.osa') != selection['atlas_sha256']
            or sha256(data/'InputKeyFrameTrajectory.txt') != selection['trajectory_sha256']):
        raise ValueError('Frozen reference identity changed')
    import open3d as o3d
    cv2.setNumThreads(1)
    out.mkdir(parents=True)
    started = time.monotonic()
    intrinsic = o3d.camera.PinholeCameraIntrinsic(meta['w'], meta['h'],
        meta['fl_x'], meta['fl_y'], meta['cx'], meta['cy'])
    volume = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=a.voxel, sdf_trunc=3*a.voxel,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8)
    observations, skipped, integrated = 0, [], []
    for i, frame in enumerate(meta['frames']):
        depth = np.load(data/frame['depth_file_path']).astype(np.float32)
        valid = np.isfinite(depth) & (depth >= .25) & (depth <= a.max_depth)
        # Reject discontinuity boundaries and unsupported temporal observations.
        valid &= cv2.erode(valid.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        depth[~valid] = 0
        if valid.sum() < 500:
            skipped.append(frame['file_path'])
            continue
        rgb = cv2.cvtColor(cv2.imread(str(data/frame['file_path'])), cv2.COLOR_BGR2RGB)
        if rgb.shape[:2] != depth.shape:
            raise ValueError('Image and depth dimensions differ')
        Twc = np.asarray(frame['transform_matrix']) @ CV_FROM_GL
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(np.ascontiguousarray(rgb)), o3d.geometry.Image(depth),
            depth_scale=1., depth_trunc=a.max_depth, convert_rgb_to_intensity=False)
        volume.integrate(rgbd, intrinsic, np.linalg.inv(Twc))
        observations += int(valid.sum()); integrated.append(frame['file_path'])
        if len(integrated) % 50 == 0:
            print(f'Fused {len(integrated)} views ({i+1}/{len(meta["frames"])}); {time.monotonic()-started:.1f}s', flush=True)
    cloud = volume.extract_point_cloud()
    before = len(cloud.points)
    if before < 10000:
        raise ValueError('Too little reconstructed surface; inspect depth coverage')
    cloud, _ = cloud.remove_radius_outlier(nb_points=6, radius=3*a.voxel)
    if not cloud.has_colors() or not np.isfinite(np.asarray(cloud.points)).all():
        raise ValueError('Fusion produced missing colors or invalid coordinates')
    assets = {}
    for name, points in [('point_cloud.ply', cloud),
                         ('web_4cm.ply', cloud.voxel_down_sample(max(.04, a.voxel))),
                         ('overview_8cm.ply', cloud.voxel_down_sample(max(.08, a.voxel)))]:
        xyz = np.asarray(points.points)
        rgb = np.uint8(np.clip(np.asarray(points.colors), 0, 1)*255+.5)
        write_ply(out/name, xyz, rgb)
        assets[name] = dict(points=len(xyz), bytes=(out/name).stat().st_size, sha256=sha256(out/name))
    if a.mesh:
        mesh = volume.extract_triangle_mesh()
        mesh.compute_vertex_normals()
        o3d.io.write_triangle_mesh(str(out/'surface_mesh.ply'), mesh, write_ascii=False)
    shutil.copyfile(data/'InputKeyFrameTrajectory.txt', out/'InputKeyFrameTrajectory.txt')
    shutil.copyfile(native/'InputManifest.json', out/'ORB_InputManifest.json')
    report = dict(mapper='Stereo-TSDF', representation='colored_point_cloud',
        native_frame=selection['native_frame'], atlas_sha256=selection['atlas_sha256'],
        trajectory_sha256=selection['trajectory_sha256'], pose_frame_consistent=True,
        world_scale=1., world_transform=np.eye(4).tolist(), pose_optimization=False,
        voxel_size_m=a.voxel, sdf_trunc_m=3*a.voxel, max_depth_m=a.max_depth,
        observations=observations, integrated_views=len(integrated), skipped_views=skipped,
        temporal_validation='Only multi-view-supported stereo depth; unsupported views skipped',
        colors='RGB observations averaged by TSDF integration',
        points_before_radius_filter=before, points=len(cloud.points), assets=assets,
        bounds_min=np.asarray(cloud.get_min_bound()).tolist(), bounds_max=np.asarray(cloud.get_max_bound()).tolist(),
        elapsed_s=time.monotonic()-started, open3d_version=o3d.__version__,
        geometry_reference='Calibrated learned stereo estimates; not surveyed ground truth',
        resolution_is_accuracy=False, dataset=str(data), native_run=str(native))
    if sha256(native/'Map.osa') != selection['atlas_sha256']:
        raise ValueError('Atlas changed during fusion')
    save_json(out/'Review.json', report)
    print(json.dumps({k: v for k, v in report.items() if k != 'skipped_views'}, indent=2))


if __name__ == '__main__':
    main()
