#!/usr/bin/env python3
"""Extract last-session AprilGrid observations and fit a new stereo calibration."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sqlite3
import struct
import time

import cv2
import numpy as np
import yaml

from generate_decxin_aprilgrid import detect, detector_parameters


def target_points(target):
    side, pitch = target['tag_size_m'], target['tag_size_m'] * (1 + target['tag_spacing_ratio'])
    result = {}
    for tag in range(target['tag_columns'] * target['tag_rows']):
        x, y = (tag % target['tag_columns']) * pitch, (tag // target['tag_columns']) * pitch
        # Official Kalibr tags have rotation=2: ArUco returns BR,BL,TL,TR.
        result[tag] = np.array([[x+side,y,0],[x,y,0],[x,y+side,0],[x+side,y+side,0]], np.float32)
    return result


def extract(bag, output, target, hz):
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import Image, Imu
    from cv_bridge import CvBridge
    bridge = CvBridge()
    meta = yaml.safe_load((bag/'metadata.yaml').read_text())['rosbag2_bagfile_information']
    streams = {'left': {}, 'right': {}}
    imu, databases = [], []
    for name in meta['relative_file_paths']:
        db = sqlite3.connect((bag/name).as_uri()+'?mode=ro', uri=True); databases.append(db)
        topics = {name: tid for tid, name in db.execute('SELECT id,name FROM topics')}
        required = ['/decxin/left/image_raw', '/decxin/right/image_raw', '/decxin/imu']
        if any(name not in topics for name in required):
            raise ValueError(f'Bag {bag} lacks one of the required raw stereo/IMU topics')
        for side in streams:
            for mid, prefix in db.execute('SELECT id,substr(data,1,12) FROM messages WHERE topic_id=? ORDER BY timestamp',
                                          (topics['/decxin/'+side+'/image_raw'],)):
                sec, ns = struct.unpack_from('<iI', prefix, 4)
                streams[side][sec*1000000000+ns] = (len(databases)-1, mid)
        for data, in db.execute('SELECT data FROM messages WHERE topic_id=? ORDER BY timestamp', (topics['/decxin/imu'],)):
            msg = deserialize_message(data, Imu)
            imu.append([msg.header.stamp.sec+msg.header.stamp.nanosec/1e9,
                        msg.angular_velocity.x,msg.angular_velocity.y,msg.angular_velocity.z,
                        msg.linear_acceleration.x,msg.linear_acceleration.y,msg.linear_acceleration.z])
    common = sorted(streams['left'].keys() & streams['right'].keys())
    chosen = []
    for stamp in common:
        if not chosen or stamp-chosen[-1] >= 1e9/hz-.5e6:
            chosen.append(stamp)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    params = detector_parameters(target['black_border_bits'])
    params.cornerRefinementMethod=cv2.aruco.CORNER_REFINE_SUBPIX
    points = target_points(target)
    observations=[]; start=time.monotonic()
    for index, stamp in enumerate(chosen):
        row={'timestamp':stamp/1e9, 'timestamp_ns':stamp}
        for side in streams:
            number,mid=streams[side][stamp]
            data=databases[number].execute('SELECT data FROM messages WHERE id=?',(mid,)).fetchone()[0]
            msg=deserialize_message(data,Image)
            gray=bridge.imgmsg_to_cv2(msg,desired_encoding='mono8')
            if gray.shape != (512,640):raise ValueError('Image geometry changed')
            corners,ids,_=detect(gray,dictionary,params)
            tags={}
            if ids is not None:
                unique,counts=np.unique(ids,return_counts=True);duplicates=set(unique[counts>1].tolist())
                for tag,c in zip(ids.flatten(),corners):
                    c=c.reshape(4,2)
                    if int(tag) not in points or int(tag) in duplicates:continue
                    if c[:,0].min()<4 or c[:,1].min()<4 or c[:,0].max()>635 or c[:,1].max()>507:continue
                    tags[str(int(tag))]=c.tolist()
            row[side]=tags
            if index in [len(chosen)//4,len(chosen)//2,3*len(chosen)//4]:
                annotated=cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR)
                if ids is not None:cv2.aruco.drawDetectedMarkers(annotated,corners,ids)
                cv2.imwrite(str(output/f'{bag.name}_{side}_{index}.png'),annotated)
        observations.append(row)
        if index%100==0:print(f'{bag.name}: detected {index}/{len(chosen)} exact pairs, {time.monotonic()-start:.1f}s',flush=True)
    for db in databases:db.close()
    array=np.asarray(imu)
    if len(array) < 2 or np.any(np.diff(array[:,0]) <= 0):
        raise ValueError(f'Bag {bag} has insufficient or non-increasing IMU timestamps')
    np.savez_compressed(output/f'{bag.name}_imu.npz',samples=array,columns=np.array(['timestamp','wx','wy','wz','ax','ay','az']))
    report={'bag':str(bag),'exact_pairs':len(common),'selected_pairs':len(chosen),'selected_hz':hz,
            'raw_timestamp_sha256':hashlib.sha256(b''.join(struct.pack('<q',s) for s in chosen)).hexdigest(),
            'imu_samples':len(array),'imu_hz':float((len(array)-1)/(array[-1,0]-array[0,0])),
            'imu_max_gap_ms':float(np.diff(array[:,0]).max()*1000),'observations':observations,
            'target_sha256':hashlib.sha256(json.dumps(target,sort_keys=True).encode()).hexdigest()}
    (output/f'{bag.name}_observations.json').write_text(json.dumps(report)+'\n')
    return report


def fit_camera(objects, images):
    flags=cv2.CALIB_FIX_K3|cv2.CALIB_USE_LU
    rms,k,d,rv,tv,std,_,per=cv2.calibrateCameraExtended(objects,images,(640,512),None,None,flags=flags,
        criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_MAX_ITER,100,1e-8))
    return {'rms':float(rms),'K':k,'D':d.reshape(1,-1),'std':std.ravel(),'per_view':per.ravel(),'rv':rv,'tv':tv}


def fit(objects,left,right):
    l=fit_camera(objects,left);r=fit_camera(objects,right)
    flags=cv2.CALIB_USE_INTRINSIC_GUESS|cv2.CALIB_FIX_K3|cv2.CALIB_USE_LU
    values=cv2.stereoCalibrate(objects,left,right,l['K'],l['D'],r['K'],r['D'],(640,512),flags=flags,
        criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_MAX_ITER,100,1e-8))
    rms,kl,dl,kr,dr,rotation,translation,_,_=values
    l.update(K=kl,D=dl.reshape(1,-1));r.update(K=kr,D=dr.reshape(1,-1))
    return {'left':l,'right':r,'rms':float(rms),'R':rotation,'T':translation}


def residuals(model, objects, left, right):
    rl,rr,pl,pr,*_=cv2.stereoRectify(model['left']['K'],model['left']['D'],model['right']['K'],model['right']['D'],
        (640,512),model['R'],model['T'],flags=cv2.CALIB_ZERO_DISPARITY,alpha=0)
    row_errors=[];reprojection=[]
    for obj,lc,rc in zip(objects,left,right):
        ul=cv2.undistortPoints(lc.reshape(-1,1,2),model['left']['K'],model['left']['D'],R=rl,P=pl).reshape(-1,2)
        ur=cv2.undistortPoints(rc.reshape(-1,1,2),model['right']['K'],model['right']['D'],R=rr,P=pr).reshape(-1,2)
        row_errors.extend(abs(ul[:,1]-ur[:,1]).tolist())
        ok,rv,tv=cv2.solvePnP(obj,lc,model['left']['K'],model['left']['D'])
        if not ok:continue
        rotation=cv2.Rodrigues(rv)[0]
        for side,rot,trans,actual in [('left',rotation,tv,lc),('right',model['R']@rotation,model['R']@tv+model['T'],rc)]:
            projected=cv2.projectPoints(obj,cv2.Rodrigues(rot)[0],trans,model[side]['K'],model[side]['D'])[0].reshape(-1,2)
            reprojection.extend(np.linalg.norm(projected-actual,axis=1).tolist())
    def stats(x):
        return {'median_px':float(np.median(x)),'p90_px':float(np.percentile(x,90)),'rms_px':float(np.sqrt(np.mean(np.square(x))))}
    return {'vertical_stereo':stats(row_errors),'joint_reprojection':stats(reprojection)}


def calibrate(session, output, reports, target):
    definitions=target_points(target)
    stereo=reports['stereo']; rows=[]
    for row in stereo['observations']:
        ids=sorted(set(row['left'])&set(row['right']),key=int)
        if len(ids)<4:continue
        obj=np.concatenate([definitions[int(i)] for i in ids]).astype(np.float32)
        left=np.concatenate([row['left'][i] for i in ids]).astype(np.float32)
        right=np.concatenate([row['right'][i] for i in ids]).astype(np.float32)
        rows.append((row['timestamp'],obj,left,right))
    if len(rows)<30:raise ValueError(f'Only {len(rows)} paired AprilGrid views; cannot fit a reliable stereo calibration')
    selected=np.unique(np.linspace(0,len(rows)-1,min(120,len(rows))).astype(int));rows=[rows[i] for i in selected]
    first=stereo['observations'][0]['timestamp']
    hold=[i for i,row in enumerate(rows) if int((row[0]-first)//5)%5==4]
    if len(hold)<10:hold=list(range(4,len(rows),5))
    train=[i for i in range(len(rows)) if i not in hold]
    def lists(indices):return tuple([[rows[i][j] for i in indices] for j in [1,2,3]])
    print(f'Fitting stereo: {len(train)} training views, {len(hold)} held-out views',flush=True)
    training=fit(*lists(train));validation=residuals(training,*lists(hold))
    print('Held-out:',json.dumps(validation),flush=True)
    model=fit(*lists(range(len(rows))))
    objects,left,right=lists(range(len(rows)))
    # Reject gross detection outliers once, then refit; report every discarded view.
    bad=[]
    for i,(obj,lc,rc) in enumerate(zip(objects,left,right)):
        err=residuals(model,[obj],[lc],[rc])['joint_reprojection']['rms_px']
        if err>max(2.,model['rms']*3):bad.append(i)
    if bad and len(rows)-len(bad)>=30:
        keep=[i for i in range(len(rows)) if i not in bad];objects,left,right=lists(keep);model=fit(objects,left,right)
    rl,rr,pl,pr,q,*_=cv2.stereoRectify(model['left']['K'],model['left']['D'],model['right']['K'],model['right']['D'],
        (640,512),model['R'],model['T'],flags=cv2.CALIB_ZERO_DISPARITY,alpha=0)
    kf=np.concatenate(left);coverage=np.ptp(kf,axis=0)/np.array([640,512])
    report={'method':'OpenCV pinhole/radtan joint stereo BA, k3 fixed to zero, raw exact-timestamp pairs',
        'selected_bag':stereo['bag'],'scale_verified':target['physical_size_verified'],'assumed_tag_size_m':target['tag_size_m'],
        'training_views':len(train),'heldout_views':len(hold),'final_views':len(objects),'discarded_selected_view_indices':bad,
        'heldout':validation,'final_residuals':residuals(model,objects,left,right),'stereo_rms_px':model['rms'],
        'baseline_m':float(np.linalg.norm(model['T'])),'R_right_from_left':model['R'].tolist(),
        'T_right_from_left_m':model['T'].ravel().tolist(),'corner_coverage_fraction':coverage.tolist(),
        'cameras':{side:{'K':model[side]['K'].tolist(),'D':model[side]['D'].ravel().tolist(),
                          'initial_monocular_std':model[side]['std'].tolist()} for side in ['left','right']},
        'rectification':{'LEFT.R':rl.tolist(),'RIGHT.R':rr.tolist(),'LEFT.P':pl.tolist(),'RIGHT.P':pr.tolist()},
        'caveats':[('Metric target dimensions were physically measured.' if target['physical_size_verified'] else
                    'Metric baseline and translations are provisional until target size is physically measured.'),
                   'Camera–IMU transform and time offset must be estimated separately; no old IMU calibration is claimed as new.']}
    (output/'stereo_calibration.json').write_text(json.dumps(report,indent=2)+'\n')
    chain={}
    for i,side in enumerate(['left','right']):
        k=model[side]['K'];entry={'camera_model':'pinhole','distortion_model':'radtan',
            'intrinsics':[float(k[0,0]),float(k[1,1]),float(k[0,2]),float(k[1,2])],
            'distortion_coeffs':model[side]['D'].ravel()[:4].tolist(),'resolution':[640,512],
            'rostopic':'/decxin/'+side+'/image_raw','cam_overlaps':[1-i]}
        if i:
            trans=np.eye(4);trans[:3,:3]=model['R'];trans[:3,3]=model['T'].ravel();entry['T_cn_cnm1']=trans.tolist()
        chain['cam'+str(i)]=entry
    scale_comment = ('# Physically measured target scale.\n' if target['physical_size_verified'] else
                     '# PROVISIONAL metric scale: physical target size has not been verified.\n')
    (output/'camchain_stereo.yaml').write_text(scale_comment+yaml.safe_dump(chain,sort_keys=False))
    np.savez_compressed(output/'stereo_model.npz',left_K=model['left']['K'],left_D=model['left']['D'],right_K=model['right']['K'],
        right_D=model['right']['D'],R=model['R'],T=model['T'],left_R=rl,right_R=rr,left_P=pl,right_P=pr)
    (output/'stereo_calibration_data.txt').write_text(
        f'Selected stereo recording: {stereo["bag"]}\n'
        f'Target tag size: {target["tag_size_m"]:.12f} m; measured: {target["physical_size_verified"]}\n'
        f'Stereo reprojection RMS: {model["rms"]:.6f} px\n'
        f'Stereo baseline: {np.linalg.norm(model["T"]):.9f} m\n'
        'Camera–IMU transform/timing: pending full inertial optimization.\n')
    print('Stereo calibration:',json.dumps({k:report[k] for k in ['stereo_rms_px','baseline_m','corner_coverage_fraction']}),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session',type=Path,required=True)
    parser.add_argument('--extract-only',action='store_true')
    parser.add_argument('--allow-provisional-target',action='store_true',
                        help='Fit a provisional result before target dimensions have been physically measured')
    args=parser.parse_args();session=args.session.expanduser().resolve();output=session/'calibration';output.mkdir(exist_ok=True)
    selection=json.loads((session/'calibration_selection.json').read_text());target=json.loads((session/'target.json').read_text())
    if not args.extract_only and not target['physical_size_verified'] and not args.allow_provisional_target:
        parser.error('Measure the target dimensions first, or explicitly request --allow-provisional-target')
    cv2.setNumThreads(2);cv2.ocl.setUseOpenCL(False)
    reports={}
    for stage,hz in [('stationary',2),('stereo',3),('inertial',12)]:
        bag=Path(selection['runs'][stage]['bag']);cache=output/f'{bag.name}_observations.json'
        cached=json.loads(cache.read_text()) if cache.exists() else None
        target_hash=hashlib.sha256(json.dumps(target,sort_keys=True).encode()).hexdigest()
        reports[stage]=(cached if cached and cached.get('target_sha256')==target_hash
                        and cached.get('bag')==str(bag) and cached.get('selected_hz')==hz
                        else extract(bag,output,target,hz))
    if not args.extract_only:calibrate(session,output,reports,target)


if __name__=='__main__':main()
