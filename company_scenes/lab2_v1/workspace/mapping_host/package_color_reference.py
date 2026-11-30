#!/usr/bin/env python3
"""Package a verified colored cloud with its exact descriptor-bearing atlas."""
import argparse
import json
import os
from pathlib import Path
import shutil

from package_reference import sha256


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('cloud', type=Path)
    p.add_argument('--resources', type=Path, required=True)
    p.add_argument('--vocabulary', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    cloud, out = a.cloud.resolve(), a.output.resolve()
    review = json.loads((cloud/'Review.json').read_text())
    resources = json.loads(a.resources.read_text())
    native, data = Path(review['native_run']), Path(review['dataset'])
    selection = json.loads((data/'selection.json').read_text())
    maps = json.loads((native/'NativeMaps.json').read_text())['maps']
    if (out.exists() or resources['exit_code'] != 0 or resources['budget_exceeded']
            or len(maps) != 1 or not maps[0]['imu_initialized'] or review['world_scale'] != 1.
            or not review['pose_frame_consistent'] or review['pose_optimization']
            or sha256(native/'Map.osa') != review['atlas_sha256']
            or sha256(data/'InputKeyFrameTrajectory.txt') != review['trajectory_sha256']
            or sha256(native/'InputManifest.json') != sha256(cloud/'ORB_InputManifest.json')):
        raise ValueError('Incomplete fusion or mismatched reference provenance')
    m = maps[0]
    files = {
        'atlas/Map.osa': native/'Map.osa',
        'sparse/map.pcd': native/f'map_{m["map_id"]}_{m["init_kf_id"]}_sparse.pcd',
        'poses/keyframes.txt': data/'InputKeyFrameTrajectory.txt',
        'calibration/source.yaml': Path(selection['dataset'])/'source_calibration.yaml',
        'calibration/host_rectified.yaml': Path(selection['dataset'])/'orbslam3.yaml',
        'reports/CloudReview.json': cloud/'Review.json',
        'reports/CloudResources.json': a.resources,
        'reports/InputManifest.json': native/'InputManifest.json',
        'reports/NativeMaps.json': native/'NativeMaps.json',
        'reports/Review.json': native/'Review.json',
    }
    if (native/'Refinement.json').exists():
        files['reports/Refinement.json'] = native/'Refinement.json'
    for name, expected in review['assets'].items():
        if Path(name).name != name or sha256(cloud/name) != expected['sha256']:
            raise ValueError('Colored cloud changed after fusion review')
        files['dense/'+name] = cloud/name
    if any(not f.is_file() for f in files.values()):
        raise ValueError('Missing reference artifact')
    out.mkdir(parents=True)
    artifacts = {}
    for name, source in files.items():
        target = out/name; target.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(source, target)
        except OSError:
            shutil.copyfile(source, target)
        artifacts[name] = dict(sha256=sha256(target), bytes=target.stat().st_size)
    manifest = dict(version=2, mapper='Stereo-TSDF', representation='colored_point_cloud',
        bundle_id=review['atlas_sha256'], map_id=m['map_id'], init_kf_id=m['init_kf_id'],
        native_frame=review['native_frame'], pose_convention='T_native_map_rectified_left_camera',
        imu_initialized=True, keyframes=m['keyframes'], sparse_points=m['points'],
        dense_points=review['points'], voxel_size_m=review['voxel_size_m'],
        vocabulary_sha256=sha256(a.vocabulary), artifacts=artifacts,
        local_frame=None, local_frame_status='Manual origin and North heading required',
        georeferenced=False, onboard_install='Sparse atlas and calibration only; dense cloud stays on host')
    (out/'reference_bundle.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
