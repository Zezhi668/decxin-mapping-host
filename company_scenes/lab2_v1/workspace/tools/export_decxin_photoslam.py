#!/usr/bin/env python3
"""Export a read-only DECXIN bag for the offline Photo-SLAM stereo/IMU runner."""
import argparse
import csv
import json
from pathlib import Path
import shutil
import sys

import cv2
import numpy as np

from decxin_dense_map import calibration, digest, image_rgb


def write_settings(source, target, camera, fps):
    """Photo-SLAM requires ORB-SLAM3 v1 settings; inputs are already rectified."""
    storage = cv2.FileStorage(str(source), cv2.FILE_STORAGE_READ)
    try:
        K = np.array(camera['K'])
        Tbc = storage.getNode('Tbc').mat()
        if Tbc is None or Tbc.shape != (4, 4) or not np.isfinite(Tbc).all():
            raise ValueError('Require a finite Tbc for the rectified left camera')
        if abs(camera['cx_difference']) > 1e-4:
            raise ValueError('Photo-SLAM Rectified mode requires equal stereo principal points')
        values = {'File.version': '1.0', 'Camera.type': 'Rectified',
                  'Camera1.fx': float(K[0, 0]), 'Camera1.fy': float(K[1, 1]),
                  'Camera1.cx': float(K[0, 2]), 'Camera1.cy': float(K[1, 2]),
                  'Camera.width': camera['width'], 'Camera.height': camera['height'],
                  'Camera.fps': max(1, round(fps)), 'Camera.RGB': 0,
                  'Stereo.b': camera['baseline_m'], 'Stereo.ThDepth': 40.,
                  'IMU.T_b_c1': Tbc, 'IMU.InsertKFsWhenLost': 0,
                  'System.SaveAtlasToFile': 'Map'}
        names = ['IMU.Frequency', 'IMU.NoiseGyro', 'IMU.NoiseAcc', 'IMU.GyroWalk', 'IMU.AccWalk',
                 'ORBextractor.nFeatures', 'ORBextractor.scaleFactor', 'ORBextractor.nLevels',
                 'ORBextractor.iniThFAST', 'ORBextractor.minThFAST',
                 'Viewer.KeyFrameSize', 'Viewer.KeyFrameLineWidth', 'Viewer.GraphLineWidth',
                 'Viewer.PointSize', 'Viewer.CameraSize', 'Viewer.CameraLineWidth',
                 'Viewer.ViewpointX', 'Viewer.ViewpointY', 'Viewer.ViewpointZ', 'Viewer.ViewpointF']
        integers = {'ORBextractor.nFeatures', 'ORBextractor.nLevels',
                    'ORBextractor.iniThFAST', 'ORBextractor.minThFAST'}
        for name in names:
            node = storage.getNode(name)
            if node.empty():
                raise ValueError(f'Missing calibration setting {name}')
            values[name] = int(node.real()) if name in integers else float(node.real())
        lines = ['%YAML:1.0', '---']
        for name, value in values.items():
            if isinstance(value, np.ndarray):
                lines += [f'{name}: !!opencv-matrix', '   rows: 4', '   cols: 4', '   dt: f',
                          '   data: '+json.dumps(value.astype(float).reshape(-1).tolist())]
            else:
                lines.append(f'{name}: {json.dumps(value)}')
        target.write_text('\n'.join(lines)+'\n')
    finally:
        storage.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bag', type=Path)
    parser.add_argument('--settings', type=Path)
    parser.add_argument('--max-fps', type=float, default=15.)
    parser.add_argument('--seconds', type=float, help='Optional short integration sample')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if not np.isfinite(args.max_fps) or args.max_fps <= 0:
        parser.error('max-fps must be finite and positive')
    if args.seconds is not None and (not np.isfinite(args.seconds) or args.seconds <= 0):
        parser.error('seconds must be finite and positive')
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'orb_slam3_si/scripts'))
    from bag_reader import Bag, select_tracking_pairs
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import Image, Imu
    bag_path = args.bag.resolve()
    settings = (args.settings or bag_path/'decxin/decxin_slam.yaml').resolve()
    camera, maps, _ = calibration(settings)
    bag = Bag(bag_path, settings)
    try:
        pairs = select_tracking_pairs(bag.pairs, args.max_fps)
        if args.seconds is not None:
            end = pairs[0][0]+round(args.seconds*1e9)
            pairs = [p for p in pairs if p[0] <= end]
        args.output.mkdir(parents=True, exist_ok=False)
        for side in ('left', 'right'):
            (args.output/side).mkdir()
        write_settings(settings, args.output/'orbslam3.yaml', camera, args.max_fps)
        shutil.copyfile(settings, args.output/'source_calibration.yaml')
        with (args.output/'stereo.csv').open('w') as stream:
            writer = csv.writer(stream)
            writer.writerow(['stamp_ns', 'left', 'right', 'raw_stamp_ns'])
            for index, (stamp, lref, rref) in enumerate(pairs):
                raw = stamp-bag.shift_ns
                for side, reference, rectification in zip(('left', 'right'), (lref, rref), maps):
                    message = deserialize_message(bag.read(reference), Image)
                    if (message.width, message.height) != (camera['width'], camera['height']):
                        raise ValueError('Recorded image dimensions changed')
                    rgb = cv2.remap(image_rgb(message), *rectification, cv2.INTER_LINEAR)
                    if not cv2.imwrite(str(args.output/side/(str(raw)+'.png')), rgb[:, :, ::-1]):
                        raise OSError('Cannot write stereo image')
                writer.writerow([stamp, f'left/{raw}.png', f'right/{raw}.png', raw])
                if (index+1) % 100 == 0:
                    print(f'Exported {index+1}/{len(pairs)} stereo pairs', flush=True)
        imu_count = 0
        with (args.output/'imu.csv').open('w') as stream:
            writer = csv.writer(stream)
            writer.writerow(['stamp_ns', 'gx', 'gy', 'gz', 'ax', 'ay', 'az'])
            for stamp, reference in bag.imu:
                if stamp < pairs[0][0]-100_000_000:
                    continue
                message = deserialize_message(bag.read(reference), Imu)
                g, a = message.angular_velocity, message.linear_acceleration
                values = [g.x, g.y, g.z, a.x, a.y, a.z]
                if not np.isfinite(values).all():
                    raise ValueError('Nonfinite IMU measurement')
                writer.writerow([stamp, *values])
                imu_count += 1
                if stamp > pairs[-1][0]:
                    break
        report = {'bag': str(bag_path), 'bag_report': bag.report, 'stereo_pairs': len(pairs),
                  'imu_samples': imu_count, 'max_fps': args.max_fps,
                  'camera': camera, 'settings_sha256': digest(settings),
                  'stereo_clock': 'raw camera stamp + Camera.timeshift; applied once at export',
                  'imu_clock': 'unchanged sensor header stamp', 'image_encoding': 'rectified BGR PNG',
                  'imu_units': 'gyro rad/s; acceleration m/s^2; original IMU axes',
                  'settings_convention': 'IMU.T_b_c1 copied from calibrated rectified-camera Tbc',
                  'local_frame': 'origin and heading not assigned yet; no geographic ground truth'}
        (args.output/'export_manifest.json').write_text(json.dumps(report, indent=2)+'\n')
        print(json.dumps(report, indent=2), flush=True)
    finally:
        bag.close()


if __name__ == '__main__':
    main()
