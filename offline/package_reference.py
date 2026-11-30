#!/usr/bin/env python3
"""Package a completed single-map ORB plus Gaussian run for ground and OPi use."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil


def sha256(path):
    result=hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):result.update(chunk)
    return result.hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('--dense-run',type=Path,help='Completed fixed-pose Gaussian run with point_cloud.ply and Review.json')
    parser.add_argument('--dataset',type=Path,required=True)
    parser.add_argument('--vocabulary',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    review=json.loads((args.run/'Review.json').read_text())
    status=json.loads((args.run/'RunStatus.json').read_text())
    maps=json.loads((args.run/'NativeMaps.json').read_text())['maps']
    if len(maps)!=1 or (not args.dense_run and not status['gaussian_trained']):
        raise ValueError('Package only a completed single-map Gaussian run; select/merge fragmented maps first')
    dense_status=None
    if args.dense_run:
        dense_status=json.loads((args.dense_run/'RunStatus.json').read_text())
        dense_review=json.loads((args.dense_run/'Review.json').read_text())
        if not dense_review['pose_frame_consistent'] or dense_review.get('resources',{}).get('exit_code')!=0:
            raise ValueError('Dense run failed pose-frame or process-completion validation')
        if (dense_status['mapper'] not in ('DiskChunGS','DN-Splatter')
                or not dense_status.get('gaussian_trained')
                or dense_status['input_keyframes']!=maps[0]['keyframes']):
            raise ValueError('Completed dense run must cover all native keyframes')
        stem=f'map_{maps[0]["map_id"]}_{maps[0]["init_kf_id"]}'
        if sha256(args.run/(stem+'_KeyFrameTrajectory.txt'))!=sha256(args.dense_run/'InputKeyFrameTrajectory.txt'):
            raise ValueError('Dense and sparse pose sources differ')
        if sha256(args.run/'InputManifest.json')!=sha256(args.dense_run/'ORB_InputManifest.json'):
            raise ValueError('Dense and sparse input recordings differ')
        if dense_status['mapper']=='DN-Splatter':
            verification=dense_review['frame_verification']
            if (verification['atlas_sha256']!=sha256(args.run/'Map.osa')
                    or dense_status.get('pose_optimization') is not False):
                raise ValueError('Offline trainer changed the sparse reference or camera poses')
    gaussians=list(args.run.glob('*_shutdown/ply/point_cloud/iteration_*/point_cloud.ply'))
    if args.dense_run:gaussians=[args.dense_run/'point_cloud.ply']
    if len(gaussians)!=1:
        raise ValueError('Expected one final Gaussian model')
    map_info=maps[0]
    stem=f'map_{map_info["map_id"]}_{map_info["init_kf_id"]}'
    files={
        'atlas/Map.osa': args.run/'Map.osa',
        'gaussian/point_cloud.ply':gaussians[0],
        'sparse/map.pcd':args.run/(stem+'_sparse.pcd'),
        'poses/keyframes.txt':args.run/(stem+'_KeyFrameTrajectory.txt'),
        'calibration/source.yaml':args.dataset/'source_calibration.yaml',
        'calibration/host_rectified.yaml':args.dataset/'orbslam3.yaml',
        'reports/Review.json':args.run/'Review.json',
        'reports/NativeMaps.json':args.run/'NativeMaps.json',
        'reports/InputManifest.json':args.run/'InputManifest.json',
    }
    if args.dense_run:
        files['reports/DenseReview.json']=args.dense_run/'Review.json'
        files['reports/DenseRunStatus.json']=args.dense_run/'RunStatus.json'
        if dense_status['mapper']=='DiskChunGS':
            files['reports/GaussianConfig.yaml']=args.dense_run/'GaussianConfig.yaml'
            files['reports/training_metrics.csv']=args.dense_run/'training_metrics.csv'
        else:
            files['reports/GaussianConfig.yaml']=Path(dense_status['config_path'])
            files['reports/DatasetReview.json']=args.dense_run/'DatasetReview.json'
            files['reports/FrameVerification.json']=args.dense_run/'FrameVerification.json'
            files['reports/DepthStatus.json']=Path(dense_status['dataset'])/'DepthStatus.json'
    if any(not p.is_file() for p in files.values()):raise ValueError('Incomplete run artifacts')
    args.output.mkdir(parents=True,exist_ok=False)
    artifacts={}
    for name,source in files.items():
        target=args.output/name;target.parent.mkdir(parents=True,exist_ok=True)
        try:os.link(source,target)
        except OSError:shutil.copyfile(source,target)
        artifacts[name]={'sha256':sha256(target),'bytes':target.stat().st_size}
    with gaussians[0].open('rb') as stream:
        vertices=None
        while True:
            line=stream.readline()
            if not line:raise ValueError('Truncated Gaussian PLY header')
            if line.startswith(b'element vertex '):vertices=int(line.split()[-1])
            if line.strip()==b'end_header':break
    atlas_hash=artifacts['atlas/Map.osa']['sha256']
    manifest={
        'version':1,'mapper':dense_status['mapper'] if args.dense_run else 'Photo-SLAM','bundle_id':atlas_hash,'map_id':map_info['map_id'],'init_kf_id':map_info['init_kf_id'],
        'native_frame':f'reference_map_{map_info["map_id"]}_{map_info["init_kf_id"]}',
        'pose_convention':'T_native_map_rectified_left_camera',
        'imu_initialized':map_info['imu_initialized'],'keyframes':map_info['keyframes'],
        'sparse_points':map_info['points'],'gaussians':vertices,
        'tracking_ok_fraction':review['tracking_ok_fraction'],
        'vocabulary_sha256':sha256(args.vocabulary),'artifacts':artifacts,
        'local_frame':None,'local_frame_status':'manual origin, heading and up selection required',
        'georeferenced':False,
        'onboard_install':'Copy this bundle excluding gaussian/; keep the full bundle on the ground host',
    }
    (args.output/'reference_bundle.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(manifest,indent=2))


if __name__=='__main__':main()
