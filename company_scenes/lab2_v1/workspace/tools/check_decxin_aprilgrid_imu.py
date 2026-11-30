#!/usr/bin/env python3
"""Independent gyro alignment/timing diagnostic from AprilGrid camera poses."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from calibrate_decxin_aprilgrid import target_points


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session',type=Path,required=True)
    args=parser.parse_args();session=args.session.resolve();out=session/'calibration'
    selection=json.loads((session/'calibration_selection.json').read_text())
    motion=Path(selection['runs']['inertial']['bag']).name
    still=Path(selection['runs']['stationary']['bag']).name
    target=json.loads((session/'target.json').read_text());definitions=target_points(target)
    report=json.loads((out/f'{motion}_observations.json').read_text())
    model=np.load(out/'stereo_model.npz');k,d=model['left_K'],model['left_D']
    poses=[]
    for row in report['observations']:
        ids=sorted(row['left'],key=int)
        if len(ids)<4:continue
        objects=np.concatenate([definitions[int(i)] for i in ids]);images=np.concatenate([row['left'][i] for i in ids]).astype(np.float32)
        ok,rv,tv,inliers=cv2.solvePnPRansac(objects,images,k,d,iterationsCount=100,reprojectionError=1.5,
                                         confidence=.999,flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok or inliers is None or len(inliers)<16:continue
        use=inliers.ravel();rv,tv=cv2.solvePnPRefineLM(objects[use],images[use],k,d,rv,tv)
        projected=cv2.projectPoints(objects[use],rv,tv,k,d)[0].reshape(-1,2)
        rms=float(np.sqrt(np.mean(np.sum((projected-images[use])**2,axis=1))))
        if rms>1.0:continue
        rcw=cv2.Rodrigues(rv)[0]
        poses.append((row['timestamp'],rcw.T,(-rcw.T@tv).ravel(),rms))
    if len(poses)<30:raise ValueError('Too few reliable target poses for gyro diagnostic')
    stamps=np.array([p[0] for p in poses]);rotations=np.array([p[1] for p in poses])
    np.savez_compressed(out/'inertial_visual_poses.npz',timestamps=stamps,R_world_camera=rotations,
                        camera_positions_world=np.array([p[2] for p in poses]),reprojection_rms=np.array([p[3] for p in poses]))
    duration=np.diff(stamps);angles=Rotation.from_matrix(rotations[:-1].transpose(0,2,1)@rotations[1:]).as_rotvec()
    omega=angles/duration[:,None]
    valid=(duration<.15)&(duration>.04)&(np.linalg.norm(omega,axis=1)>.1)&(np.linalg.norm(omega,axis=1)<5)
    t0,t1=stamps[:-1][valid],stamps[1:][valid];visual=omega[valid];dt=duration[valid]
    imu=np.load(out/f'{motion}_imu.npz')['samples'];origin=imu[0,0]
    time=imu[:,0]-origin;t0=t0-origin;t1=t1-origin
    integrals=cumulative_trapezoid(imu[:,1:4],time,axis=0,initial=0.)
    stationary=np.load(out/f'{still}_imu.npz')['samples'];bias=stationary[:,1:4].mean(0)
    def average(shift):
        return np.column_stack([(np.interp(t1+shift,time,integrals[:,j])-np.interp(t0+shift,time,integrals[:,j]))/dt for j in range(3)])
    candidates=[]
    for shift in np.arange(-.1,.1001,.002):
        measured=average(shift)-bias
        rotation,_=Rotation.align_vectors(measured,visual)
        error=np.linalg.norm(measured-rotation.apply(visual),axis=1)
        candidates.append((float(np.median(error)),shift,rotation.as_rotvec()))
    _,initial_shift,initial_rot=min(candidates,key=lambda r:r[0])
    weights=dt/np.median(dt)
    def residual(parameters):
        delta=average(parameters[3])-Rotation.from_rotvec(parameters[:3]).apply(visual)-parameters[4:7]
        return np.r_[(delta*weights[:,None]).ravel(),(parameters[4:7]-bias)/.003*.04]
    solution=least_squares(residual,np.r_[initial_rot,initial_shift,bias],loss='huber',f_scale=.04,
        bounds=(np.r_[[-np.inf]*3,-.1,[-.05]*3],np.r_[[np.inf]*3,.1,[.05]*3]),max_nfev=200,xtol=1e-10,ftol=1e-10,gtol=1e-10)
    rbc=Rotation.from_rotvec(solution.x[:3]).as_matrix();shift=solution.x[3]
    errors=np.linalg.norm(average(shift)-(visual@rbc.T+solution.x[4:7]),axis=1)
    old=cv2.FileStorage(str(Path(__file__).resolve().parents[1]/'src/orbslam3_decxin/config/decxin_slam.yaml'),cv2.FILE_STORAGE_READ)
    old_r=old.getNode('Tbc').mat()[:3,:3]@old.getNode('LEFT.R').mat();old_shift=old.getNode('Camera.timeshift').real();old.release()
    previous_errors=np.linalg.norm(average(old_shift)-(visual@old_r.T+bias),axis=1)
    result={'method':'Diagnostic only: visual PnP rotation increments versus mean gyro; full spline inertial calibration follows.',
        'camera_pose_count':len(poses),'used_intervals':len(visual),'R_body_from_raw_camera':rbc.tolist(),
        'camera_to_imu_time_shift_s':float(shift),'time_convention':'t_imu = t_camera_header + shift',
        'gyro_bias_rad_s':solution.x[4:7].tolist(),'stationary_gyro_mean_rad_s':bias.tolist(),
        'angular_excitation_singular_values':np.linalg.svd(visual,compute_uv=False).tolist(),
        'median_gyro_residual_rad_s':float(np.median(errors)),'p90_gyro_residual_rad_s':float(np.percentile(errors,90)),
        'previous_median_gyro_residual_rad_s':float(np.median(previous_errors)),
        'rotation_difference_from_previous_deg':float(np.degrees(Rotation.from_matrix(rbc@old_r.T).magnitude())),
        'previous_time_shift_s':old_shift,'time_shift_grid':[[a,float(b)] for a,b,_ in candidates],
        'translation_estimated':False,'fully_calibrated_imu':False,
        'caveats':['Mean gyro integration over each short interval approximates full SO(3) preintegration.',
                   'This check does not estimate accelerometer bias, lever arm or random walk.']}
    (out/'gyro_alignment_diagnostic.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='time_shift_grid'},indent=2),flush=True)


if __name__=='__main__':main()
