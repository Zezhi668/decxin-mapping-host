#!/usr/bin/env python3
"""Export a completed Kalibr result to an explicitly separate ORB-SLAM3 YAML."""
import argparse
import hashlib
import json
import re
from pathlib import Path

import cv2
import numpy as np
import yaml

from calibrate_decxin_stereo import settings_values, write_settings


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session',type=Path,required=True)
    parser.add_argument('--settings-template',type=Path,
                        default=Path(__file__).resolve().parents[1]/'orb_slam3_si/config/decxin.yaml',
                        help='Retain runtime/feature settings from this file; calibration values are replaced')
    args=parser.parse_args();session=args.session.expanduser().resolve();out=session/'calibration'
    selection=json.loads((session/'calibration_selection.json').read_text())
    motion=Path(selection['runs']['inertial']['bag']).name
    fit_exit=json.loads((out/'kalibr/fit_exit.json').read_text())
    if fit_exit['exit_status'] != 0:
        raise ValueError('The Kalibr fit did not complete successfully')
    if fit_exit.get('bag') not in (motion, motion+'.bag'):
        raise ValueError('Fit exit report does not match the selected motion recording')
    chain_path=out/'kalibr'/f'{motion}-camchain-imucam.yaml'
    chain=yaml.safe_load(chain_path.read_text());stereo=json.loads((out/'stereo_calibration.json').read_text())
    model=np.load(out/'stereo_model.npz');imu=yaml.safe_load((out/'kalibr/imu.yaml').read_text())
    ci=np.asarray(chain['cam0']['T_cam_imu'],float)
    if ci.shape!=(4,4) or not np.all(np.isfinite(ci)):raise ValueError('Invalid camera–IMU transform')
    if not np.allclose(ci[3],[0,0,0,1],atol=1e-8):raise ValueError('Invalid homogeneous transform row')
    if not np.allclose(ci[:3,:3].T@ci[:3,:3],np.eye(3),atol=1e-5) or abs(np.linalg.det(ci[:3,:3])-1)>1e-5:
        raise ValueError('Non-orthonormal camera–IMU rotation')
    bc=np.linalg.inv(ci)
    rect_to_raw=np.eye(4);rect_to_raw[:3,:3]=model['left_R'].T
    tbc=bc@rect_to_raw
    shift=float(chain['cam0']['timeshift_cam_imu'])
    if not np.isfinite(shift):raise ValueError('Invalid camera/IMU time shift')
    report_path=out/'kalibr'/f'{motion}-results-imucam.txt'
    report_text=report_path.read_text()
    residual_text=report_text.split('\nResiduals\n',1)[1].split('\nTransformation',1)[0]
    residuals={}
    for line in residual_text.splitlines():
        match=re.match(r'(.+?):\s+mean (\S+), median (\S+), std: (\S+)',line)
        if match:
            residuals[match[1].strip()]={key:float(value) for key,value in zip(
                ('mean','median','std'),match.groups()[1:])}
    if len(residuals) != 4:
        raise ValueError('Cannot read all camera/gyro/accelerometer residual statistics')
    source=args.settings_template.expanduser().resolve()
    proposal=settings_values(source)
    for prefix,side in [('LEFT','left'),('RIGHT','right')]:
        proposal.update({prefix+'.K':model[side+'_K'],prefix+'.D':model[side+'_D'],
                         prefix+'.R':model[side+'_R'],prefix+'.P':model[side+'_P'],
                         prefix+'.width':640,prefix+'.height':512})
    p=model['left_P'];proposal.update({'Camera.fx':float(p[0,0]),'Camera.fy':float(p[1,1]),
        'Camera.cx':float(p[0,2]),'Camera.cy':float(p[1,2]),'Camera.bf':float(-model['right_P'][0,3]),
        'Camera.k1':0.,'Camera.k2':0.,'Camera.p1':0.,'Camera.p2':0.,'Camera.timeshift':shift,
        'Tbc':tbc.astype(np.float32),'IMU.Frequency':int(round(imu['update_rate'])),
        'IMU.NoiseGyro':float(imu['gyroscope_noise_density']),'IMU.NoiseAcc':float(imu['accelerometer_noise_density']),
        'IMU.GyroWalk':float(imu['gyroscope_random_walk']),'IMU.AccWalk':float(imu['accelerometer_random_walk'])})
    destination=out/'decxin_slam_recalibrated.yaml';write_settings(destination,proposal)
    scale_verified=bool(stereo['scale_verified'])
    text=destination.read_text();text=text.replace('# PROPOSAL ONLY: review proposal.json; active settings were not changed.',
        '# CANDIDATE calibration: review fit and excluded-motion validation before adoption.\n'
        + ('# Metric target scale was physically measured.\n' if scale_verified else
           '# PROVISIONAL metric scale: target dimensions have not been physically verified.\n')
        + '# Camera-IMU spatial/time fit; noise parameters are explicit priors.\n'
        '# Raw input 640x512 is rectified by orb_slam3_si.\n'
        '# Tbc = inverse(Kalibr T_cam_imu) * [LEFT.R^T,0].\n'
        '# t_imu = t_camera_header + Camera.timeshift (apply once).')
    destination.write_text(text)
    preparation_path=out/'kalibr/preparation.json'
    preparation=json.loads(preparation_path.read_text()) if preparation_path.exists() else None
    unit_path=session/'unit.json'
    result={'status':'candidate_needs_validation','selected_recordings':selection['runs'],'stereo':stereo,'T_body_from_raw_camera':bc.tolist(),
        'T_raw_camera_from_imu':ci.tolist(),'T_body_from_rectified_camera':tbc.tolist(),
        'camera_to_imu_time_shift_s':shift,'time_convention':'t_imu = t_camera_header + shift',
        'all_camera_time_shifts_s':{name:float(cam['timeshift_cam_imu']) for name,cam in chain.items()},
        'right_minus_left_time_shift_s':float(chain['cam1']['timeshift_cam_imu'])-shift,
        'visual_inertial_fit_residuals':residuals,'kalibr_fit_exit_status':fit_exit['exit_status'],
        'kalibr_report_text':str(report_path),
        'imu_noise_input':imu,'imu_axis_scales_estimated':False,'imu_random_walk_estimated':False,
        'physical_scale_verified':scale_verified,'native_settings':str(destination),'active_settings_changed':False,
        'unit':json.loads(unit_path.read_text()) if unit_path.exists() else None,
        'preparation':preparation,'settings_template':str(source),'independent_mapping_validation_completed':False,
        'kalibr_result_source':str(chain_path),'kalibr_result_sha256':hashlib.sha256(chain_path.read_bytes()).hexdigest(),
        'native_settings_sha256':hashlib.sha256(destination.read_bytes()).hexdigest(),
        'caveats':[('Metric target dimensions were physically measured.' if scale_verified else
                    'Metric translations depend on unverified target dimensions.'),
                   'Applies only to the identified physical camera/IMU rig, image geometry and focus setting.',
                   'Fit convergence is not proof of mapping accuracy; validate a separate recording.',
                   'IMU axis scales/misalignment and long-term random-walk parameters were not recalibrated.']}
    (out/'calibration_data.json').write_text(json.dumps(result,indent=2)+'\n')
    summary=(out/'stereo_calibration_data.txt').read_text().replace(
        'Camera–IMU transform/timing: pending full inertial optimization.\n', '')
    summary += f'\nCamera–IMU calibration (selected {motion} recording)\n'
    summary += 'Time convention: t_imu = t_camera_header + shift\n'
    summary += f'shift_s={shift:.12f}\n'
    summary += 'T_body_from_raw_camera=\n' + np.array2string(bc,precision=12) + '\n'
    summary += 'T_body_from_rectified_camera (ORB-SLAM3 Tbc)=\n' + np.array2string(tbc,precision=12) + '\n'
    summary += '\nFinal dynamic visual-inertial residuals (not stereo-only fit errors):\n'
    for label,values in residuals.items():
        summary += f"{label}: mean={values['mean']:.9f}, median={values['median']:.9f}, std={values['std']:.9f}\n"
    summary += '\nIMU noise parameters used (random walks retained, not newly estimated):\n'
    for key in ('update_rate','gyroscope_noise_density','accelerometer_noise_density',
                'gyroscope_random_walk','accelerometer_random_walk'):
        summary += f'{key}={imu[key]}\n'
    summary += '\nApplies only to this physical camera/IMU rig, geometry and focus.\n'
    summary += 'IMU axis scales/misalignment were not estimated.\n'
    summary += f'Target physical scale verified: {scale_verified}\n'
    summary += 'Independent mapping validation on a new recording is pending.\n'
    summary += f'ORB-SLAM3 settings: {destination}\n'
    (out/'calibration_data.txt').write_text(summary)
    print(destination)
    print(json.dumps({'shift_s':shift,'T_body_from_raw_camera':bc.tolist(),'translation_norm_m':float(np.linalg.norm(bc[:3,3]))},indent=2))


if __name__=='__main__':main()
