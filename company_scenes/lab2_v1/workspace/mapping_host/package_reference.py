#!/usr/bin/env python3
"""Package a completed single-map ORB plus Gaussian run for ground and OPi use."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil


def sha256(path):
    result=hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):result.update(chunk)
    return result.hexdigest()


def validate_calibration_export(run, dataset):
    """Bind onboard settings to the actual export used by the saved atlas."""
    manifest_path = dataset/'export_manifest.json'
    if sha256(manifest_path) != sha256(run/'InputManifest.json'):
        raise ValueError('Package dataset differs from the native reference export')
    manifest = json.loads(manifest_path.read_text())
    calibration_hash = sha256(dataset/'source_calibration.yaml')
    if manifest.get('settings_sha256') != calibration_hash:
        raise ValueError('Source calibration changed after the native reference export')
    update = manifest.get('calibration_update')
    if update:
        if (update.get('candidate_calibration_sha256') != calibration_hash
                or update.get('calibration_report_sha256') != sha256(dataset/'calibration_data.json')
                or json.loads((dataset/'CalibrationUpdate.json').read_text()) != update):
            raise ValueError('Corrected calibration evidence differs from the native reference export')
    return manifest


def validate_registration(path, atlas, reference_trajectory, dense_ply):
    """Recheck immutable inputs and the actual transform, not only accepted=true."""
    from registration import SimilarityTransform, estimate_registration, load_tum
    import numpy as np
    report=json.loads(path.read_text())
    if report.get('accepted') is not True or report.get('rejection_reasons') or report.get('model') not in ('SE3','Sim3'):
        raise ValueError('Dense/reference registration was not accepted')
    expected={'atlas':atlas,'reference_trajectory':reference_trajectory,'dense_ply':dense_ply}
    inputs=report['inputs']
    for name,source in expected.items():
        if inputs[name]['sha256']!=sha256(source):
            raise ValueError('Registration input hash mismatch: '+name)
    dense_trajectory=Path(inputs['dense_trajectory']['path'])
    if not dense_trajectory.is_file() or sha256(dense_trajectory)!=inputs['dense_trajectory']['sha256']:
        raise ValueError('Registered dense camera trajectory changed')
    if (report.get('atlas_sha256')!=inputs['atlas']['sha256']
            or report.get('dense_ply_sha256')!=inputs['dense_ply']['sha256']):
        raise ValueError('Registration identity fields disagree')
    gates=report['acceptance_gates']
    checked=estimate_registration(load_tum(reference_trajectory),load_tum(dense_trajectory),
        similarity=report['model']=='Sim3',identity=report.get('identity_verified',False),
        timestamp_tolerance_s=report['timestamp_tolerance_s'],
        minimum_training_inlier_fraction=gates['minimum_training_inlier_fraction'],
        position_rmse_m=gates['heldout_position_rmse_m'],position_p95_m=gates['heldout_position_p95_m'],
        position_max_m=gates['heldout_position_max_m'],orientation_p95_degrees=gates['heldout_orientation_p95_degrees'],
        orientation_max_degrees=gates['heldout_orientation_max_degrees'],segment_bias_m=gates['maximum_segment_bias_m'],
        segments=len(report['segments']))
    actual=SimilarityTransform.from_dict(report['transform'])
    fitted=SimilarityTransform.from_dict(checked['transform'])
    if (not checked['accepted'] or checked['matched_pairs']!=report['matched_pairs']
            or report['transform'].get('direction')!=checked['transform']['direction']
            or abs(actual.scale-fitted.scale)>1e-7
            or not np.allclose(actual.rotation,fitted.rotation,atol=1e-7,rtol=0)
            or not np.allclose(actual.translation,fitted.translation,atol=1e-7,rtol=0)):
        raise ValueError('Registration transform or held-out validation does not match immutable camera poses')
    return report,dense_trajectory


def validate_constraints(dense_run,status,review):
    """Use the independently exported PLY shape review against configured bounds."""
    check=json.loads((dense_run/'ConstraintCheck.json').read_text())
    settings=json.loads((dense_run/'TrainingSettings.json').read_text())
    arguments=settings['arguments']
    shape=review['model']['shape']
    low,high,aspect=[float(arguments[name]) for name in ('min_sigma','max_sigma','max_aspect')]
    actual_low,actual_high,actual_aspect=[float(shape[name]) for name in ('sigma_min_m','sigma_max_m','aspect_max')]
    if (not all(math.isfinite(v) for v in (low,high,aspect,actual_low,actual_high,actual_aspect))
            or not 0<low<=high or aspect<1 or not 0<actual_low<=actual_high or actual_aspect<1
            or check.get('passed') is not True or check.get('scales_finite') is not True
            or status.get('constraints_passed') is not True
            or arguments.get('profile')!='constrained'
            or actual_low<low*(1-1e-5) or actual_high>high*(1+1e-5) or actual_aspect>aspect*(1+1e-5)
            or shape['count']<=0 or shape['count']!=status['gaussians'] or check['gaussians']!=status['gaussians']
            or shape['count']>int(arguments['gaussian_target'])):
        raise ValueError('Independent Gaussian PLY shape violates constrained training bounds')
    return {'minimum_sigma_m':low,'maximum_sigma_m':high,'maximum_aspect':aspect,
            'gaussian_budget':int(arguments['gaussian_target']),'independent_ply_shape_checked':True}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('--dense-run',type=Path,help='Completed fixed-pose Gaussian run with point_cloud.ply and Review.json')
    parser.add_argument('--dataset',type=Path,required=True)
    parser.add_argument('--vocabulary',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--registration',type=Path,help='Accepted immutable reference-to-dense registration report')
    parser.add_argument('--scene-id',help='Manually selected persistent scene identifier')
    args=parser.parse_args()
    if args.registration and not args.dense_run:
        raise ValueError('Explicit registration requires a reviewed --dense-run')
    if args.scene_id and not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,127}',args.scene_id):
        raise ValueError('Scene ID must contain only letters, digits, underscore, dot or hyphen')
    input_manifest = validate_calibration_export(args.run, args.dataset)
    review=json.loads((args.run/'Review.json').read_text())
    status=json.loads((args.run/'RunStatus.json').read_text())
    maps=json.loads((args.run/'NativeMaps.json').read_text())['maps']
    if len(maps)!=1 or (not args.dense_run and not status['gaussian_trained']):
        raise ValueError('Package only a completed single-map Gaussian run; select/merge fragmented maps first')
    dense_status=None
    registration=None
    dense_trajectory=None
    constraint_bounds=None
    if args.dense_run:
        dense_status=json.loads((args.dense_run/'RunStatus.json').read_text())
        dense_review=json.loads((args.dense_run/'Review.json').read_text())
        if ((not args.registration and not dense_review['pose_frame_consistent'])
                or dense_review.get('resources',{}).get('exit_code')!=0
                or dense_review.get('resources',{}).get('budget_exceeded')):
            raise ValueError('Dense run failed pose-frame or process-completion validation')
        if ((not args.registration and dense_status['mapper'] not in ('DiskChunGS','DN-Splatter','gsplat-MCMC'))
                or (dense_status['mapper'] in ('DN-Splatter','gsplat-MCMC') and not dense_status.get('gaussian_trained'))
                or (dense_status['mapper']=='DiskChunGS' and dense_status.get('gaussian_iterations',0)<=0)
                or (args.registration and (not dense_status.get('mapper') or not dense_status.get('gaussian_trained')))
                or dense_status['input_keyframes']!=maps[0]['keyframes']):
            raise ValueError('Completed dense run must cover all native keyframes')
        stem=f'map_{maps[0]["map_id"]}_{maps[0]["init_kf_id"]}'
        if sha256(args.run/(stem+'_KeyFrameTrajectory.txt'))!=sha256(args.dense_run/'InputKeyFrameTrajectory.txt'):
            raise ValueError('Dense and sparse pose sources differ')
        if sha256(args.run/'InputManifest.json')!=sha256(args.dense_run/'ORB_InputManifest.json'):
            raise ValueError('Dense and sparse input recordings differ')
        if args.registration:
            registration,dense_trajectory=validate_registration(args.registration,args.run/'Map.osa',
                args.run/(stem+'_KeyFrameTrajectory.txt'),args.dense_run/'point_cloud.ply')
        if dense_status['mapper'] in ('DN-Splatter','gsplat-MCMC') or registration:
            verification=dense_review['frame_verification']
            if (verification['atlas_sha256']!=sha256(args.run/'Map.osa')
                    or not verification.get('post_training_checked')
                    or verification['trajectory_sha256']!=sha256(args.dense_run/'InputKeyFrameTrajectory.txt')
                    or dense_review['model']['sha256']!=sha256(args.dense_run/'point_cloud.ply')
                    or dense_review['gaussians']!=dense_status['gaussians']):
                raise ValueError('Offline trainer changed immutable source provenance or reviewed model')
            if not registration:
                if (dense_status.get('pose_optimization') is not False or verification['world_scale']!=1.
                        or verification['max_camera_matrix_difference']>2e-6):
                    raise ValueError('Offline trainer changed the sparse reference or camera poses')
            else:
                # A separately optimized mapper must bind its reviewed final
                # camera export, in addition to its immutable source poses.
                changed=(dense_status.get('pose_optimization') is not False or verification.get('world_scale')!=1.
                         or verification.get('max_camera_matrix_difference',float('inf'))>2e-6
                         or registration['inputs']['dense_trajectory']['sha256']!=verification['trajectory_sha256'])
                if changed and verification.get('dense_trajectory_sha256')!=registration['inputs']['dense_trajectory']['sha256']:
                    raise ValueError('Optimized dense camera poses are not bound to the model review')
        if dense_status.get('profile')=='constrained' or (args.dense_run/'ConstraintCheck.json').exists():
            constraint_bounds=validate_constraints(args.dense_run,dense_status,dense_review)
    gaussians=list(args.run.glob('*_shutdown/ply/point_cloud/iteration_*/point_cloud.ply'))
    if args.dense_run:gaussians=[args.dense_run/'point_cloud.ply']
    if len(gaussians)!=1:
        raise ValueError('Expected one final Gaussian model')
    with gaussians[0].open('rb') as stream:
        vertices=None
        while True:
            line=stream.readline()
            if not line:raise ValueError('Truncated Gaussian PLY header')
            if line.startswith(b'element vertex '):vertices=int(line.split()[-1])
            if line.strip()==b'end_header':break
    if vertices is None or vertices<=0 or (args.dense_run and dense_review.get('gaussians',vertices)!=vertices):
        raise ValueError('Gaussian PLY count does not match its independent review')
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
    # Keep full-rate camera poses and native SI evidence when the reference
    # came from the company's bag rather than the older host frontend.
    full_trajectory=args.run/(stem+'_CameraTrajectory.txt')
    if full_trajectory.is_file():
        files['poses/camera_trajectory.txt']=full_trajectory
    for name in ('SIImport.json', 'SI_Alignment.json', 'SI_TrackingHealth.csv', 'SI_RuntimeIdentity.json'):
        if (args.run/name).is_file():
            files['reports/'+name]=args.run/name
    if input_manifest.get('calibration_update'):
        files['calibration/calibration_data.json'] = args.dataset/'calibration_data.json'
        files['reports/CalibrationUpdate.json'] = args.dataset/'CalibrationUpdate.json'
    if (args.run/'Refinement.json').is_file():
        files['reports/Refinement.json']=args.run/'Refinement.json'
    if args.dense_run:
        files['reports/DenseReview.json']=args.dense_run/'Review.json'
        files['reports/DenseRunStatus.json']=args.dense_run/'RunStatus.json'
        if registration:
            files['registration/reference_to_dense.json']=args.registration
            files['poses/dense_keyframes.txt']=dense_trajectory
        if constraint_bounds:
            files['reports/ConstraintCheck.json']=args.dense_run/'ConstraintCheck.json'
            files['reports/TrainingSettings.json']=args.dense_run/'TrainingSettings.json'
            if (args.dense_run/'DepthSupervision.json').is_file():
                files['reports/DepthSupervision.json']=args.dense_run/'DepthSupervision.json'
        if dense_status['mapper']=='DiskChunGS':
            files['reports/GaussianConfig.yaml']=args.dense_run/'GaussianConfig.yaml'
            files['reports/training_metrics.csv']=args.dense_run/'training_metrics.csv'
        else:
            files['reports/GaussianConfig.yaml']=Path(dense_status['config_path'])
            files['reports/DatasetReview.json']=args.dense_run/'DatasetReview.json'
            files['reports/FrameVerification.json']=args.dense_run/'FrameVerification.json'
            files['reports/DepthStatus.json']=Path(dense_status['dataset'])/'DepthStatus.json'
            comparison=args.dense_run/'heldout_comparison.png'
            if comparison.is_file():files['reports/heldout_comparison.png']=comparison
    if any(not p.is_file() for p in files.values()):raise ValueError('Incomplete run artifacts')
    args.output.mkdir(parents=True,exist_ok=False)
    artifacts={}
    for name,source in files.items():
        target=args.output/name;target.parent.mkdir(parents=True,exist_ok=True)
        try:os.link(source,target)
        except OSError:shutil.copyfile(source,target)
        artifacts[name]={'sha256':sha256(target),'bytes':target.stat().st_size}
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
        'sensor_units':input_manifest.get('imu_units', 'See reports/InputManifest.json'),
        'onboard_install':'Copy the full bundle for the OPi HTTP viewer; a split ground/onboard deployment may omit gaussian/ only when using the separate onboard installer',
    }
    if registration:
        manifest.update(version=3,representation='gaussian_splats',scene_id=args.scene_id or args.output.name,
                        registration='registration/reference_to_dense.json',dense_pose_convention='T_dense_map_left_rectified_optical')
    elif args.scene_id:
        manifest['scene_id']=args.scene_id
    if constraint_bounds:
        manifest['gaussian_constraints']=constraint_bounds
    (args.output/'reference_bundle.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(manifest,indent=2))


if __name__=='__main__':main()
