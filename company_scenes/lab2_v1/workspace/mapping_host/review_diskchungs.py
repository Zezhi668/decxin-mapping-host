#!/usr/bin/env python3
"""Check dense/sparse pose-frame agreement and completed chunk artifacts."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from export_diskchungs_ply import chunks

def rotation(q):
    x,y,z,w=q/np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],[2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],[2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])

p=argparse.ArgumentParser();p.add_argument('run',type=Path);p.add_argument('--resources',type=Path);a=p.parse_args()
s=json.loads((a.run/'RunStatus.json').read_text());scene=a.run/(str(s['gaussian_iterations'])+'_shutdown/data')
if s['mapper']!='DiskChunGS' or s['gaussian_iterations']<=0:raise ValueError('No completed DiskChunGS training')
poses=np.atleast_2d(np.loadtxt(a.run/'InputKeyFrameTrajectory.txt'))
ledger=list(csv.DictReader((a.run/'ProcessedKeyframes.csv').open()))
selected=[(pose,row) for pose,row in zip(poses,ledger) if row['selected']=='1']
cameras=json.loads((scene/'cameras.json').read_text())
if len(ledger)!=len(poses) or len(selected)!=len(cameras) or len(cameras)!=s['mapped_keyframes']:raise ValueError('Incomplete frame ledger')
position_errors=[];rotation_errors=[]
for camera,(pose,row) in zip(sorted(cameras,key=lambda x:x['id']),selected):
    if abs(float(row['stamp_ns'])*1e-9-pose[0])>2e-6:raise ValueError('Frame timestamp mismatch')
    position_errors.append(float(np.linalg.norm(np.array(camera['position'])-pose[1:4])))
    rotation_errors.append(float(np.linalg.norm(np.array(camera['rotation'])-rotation(pose[4:8]))))
if max(position_errors)>1e-4 or max(rotation_errors)>1e-4:raise ValueError('Dense and native pose frames diverged')
records=chunks(scene);total=sum(n for _,n in records)
if total<=0:raise ValueError('Empty Gaussian scene')
report={'status':s,'scene':str(scene),'chunks':len(records),'gaussians':total,'max_camera_position_difference_m':max(position_errors),'max_camera_rotation_matrix_difference':max(rotation_errors),'pose_frame_consistent':True,'metric_accuracy_measured':False,'manual_origin_and_heading_assigned':False}
if a.resources:
    resources=json.loads(a.resources.read_text())
    if resources['exit_code']!=0:raise ValueError('Mapper process did not exit successfully')
    report['resources']=resources
(a.run/'Review.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
