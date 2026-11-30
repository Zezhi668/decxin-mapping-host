#!/usr/bin/env python3
"""Compare supplied stereo rectifications on identical raw bag correspondences."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import Image
from replay_decxin_bag import Bag
from check_decxin_sensors import image_gray, rectification, stereo_frame, summarize, sample_image


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bag',type=Path)
    parser.add_argument('--settings',type=Path,action='append',required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    cv2.setNumThreads(1)
    models=[]
    for path in args.settings:
        model=rectification(path);fs=cv2.FileStorage(str(path),cv2.FILE_STORAGE_READ)
        model['matrices']={s.lower():[fs.getNode(f'{s}.{k}').mat() for k in ('K','D','R','P')] for s in ('LEFT','RIGHT')}
        fs.release();models.append(model)
    detector=cv2.SIFT_create(nfeatures=3500);matcher=cv2.BFMatcher(cv2.NORM_L2)
    bag=Bag(args.bag,args.settings[0]);rows=[[] for _ in models];residuals=[[] for _ in models]
    try:
        for seconds in np.linspace(20,210,12):
            stamp,l,r=min(bag.pairs,key=lambda p:abs(p[0]-bag.pairs[0][0]-seconds*1e9))
            left=image_gray(deserialize_message(bag.read(l),Image));right=image_gray(deserialize_message(bag.read(r),Image))
            for i,(path,model) in enumerate(zip(args.settings,models)):
                cv2.setRNGSeed(1708) # Identical raw fundamental RANSAC across models.
                row,points=stereo_frame(stamp-bag.shift_ns,left,right,model,detector,matcher,.75)
                row['recorded_seconds']=float((stamp-bag.pairs[0][0])/1e9);rows[i].append(row)
                if points is not None:residuals[i].extend(points[2].tolist())
        result={'bag':str(args.bag),'method':'Same raw mutual SIFT matches, identical fundamental RANSAC seed, supplied rectification, clipped to each actual rectified view.',
                'calibrations':[],'active_settings_changed':False}
        for path,values,samples in zip(args.settings,residuals,rows):
            result['calibrations'].append({'settings':str(path),'vertical_signed_px':summarize(values),
                                           'vertical_abs_px':summarize(np.abs(values)), 'samples':samples})
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps([{k:v for k,v in c.items() if k!='samples'} for c in result['calibrations']],indent=2))
    finally:bag.close()


if __name__=='__main__':main()
