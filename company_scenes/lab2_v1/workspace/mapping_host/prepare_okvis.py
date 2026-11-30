#!/usr/bin/env python3
"""Expose an exported DECXIN stereo/IMU recording as a standalone EuRoC dataset."""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import yaml


class OpenCvDumper(yaml.SafeDumper):
    def increase_indent(self, flow=False, indentless=False):
        return super().increase_indent(flow, False)


def sequence(dumper, value):
    return dumper.represent_sequence('tag:yaml.org,2002:seq', value,
        flow_style=all(not isinstance(x, (list, dict)) for x in value))


OpenCvDumper.add_representer(list, sequence)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('dataset', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--template', type=Path, required=True)
    a = p.parse_args()
    data, out = a.dataset.resolve(), a.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    config = yaml.safe_load('\n'.join(a.template.read_text().splitlines()[1:]))
    camera = cv2.FileStorage(str(data/'orbslam3.yaml'), cv2.FILE_STORAGE_READ)
    Tbc = camera.getNode('IMU.T_b_c1').mat().astype(float)
    baseline = camera.getNode('Stereo.b').real()
    for i, c in enumerate(config['cameras']):
        offset = np.eye(4); offset[0, 3] = i*baseline
        c.update(T_SC=(Tbc @ offset).reshape(-1).tolist(),
            image_dimension=[int(camera.getNode('Camera.'+s).real()) for s in ('width', 'height')],
            distortion_coefficients=[0., 0., 0., 0.], distortion_type='radialtangential',
            focal_length=[camera.getNode('Camera1.'+s).real() for s in ('fx', 'fy')],
            principal_point=[camera.getNode('Camera1.'+s).real() for s in ('cx', 'cy')],
            cam_model='pinhole', camera_type='gray', mapping=False, mapping_rectification=False, slam_use='okvis')
    config['camera_parameters']['image_delay'] = 0.  # Camera shift is already in stereo.csv.
    config['camera_parameters']['timestamp_tolerance'] = .000001
    config['imu_parameters'].update(use=True,
        sigma_g_c=camera.getNode('IMU.NoiseGyro').real(), sigma_a_c=camera.getNode('IMU.NoiseAcc').real(),
        sigma_gw_c=camera.getNode('IMU.GyroWalk').real(), sigma_aw_c=camera.getNode('IMU.AccWalk').real(),
        g0=[0., 0., 0.], a0=[0., 0., 0.], g=9.81)
    config['frontend_parameters'].update(use_cnn=False)
    config['estimator_parameters'].update(enforce_realtime=False, do_loop_closures=True, do_final_ba=True)
    config['output_parameters'].update(display_topview=False, display_matches=False,
        display_overhead=False, enable_submapping=False)
    camera.release()
    (out/'okvis.yaml').write_text('%YAML:1.0\n'+yaml.dump(config, Dumper=OpenCvDumper, sort_keys=False))
    with (data/'stereo.csv').open() as f:
        exposures = list(csv.DictReader(f))
    for i, side in enumerate(('left', 'right')):
        folder = out/'mav0'/f'cam{i}'
        (folder/'data').mkdir(parents=True)
        with (folder/'data.csv').open('w') as f:
            f.write('#timestamp [ns],filename\n')
            for e in exposures:
                name = e['stamp_ns']+'.png'
                (folder/'data'/name).symlink_to(data/e[side])
                f.write(e['stamp_ns']+','+name+'\n')
    folder = out/'mav0/imu0'; folder.mkdir()
    with (data/'imu.csv').open() as source, (folder/'data.csv').open('w') as f:
        f.write('#timestamp [ns],w_RS_S_x [rad s^-1],w_RS_S_y [rad s^-1],w_RS_S_z [rad s^-1],a_RS_S_x [m s^-2],a_RS_S_y [m s^-2],a_RS_S_z [m s^-2]\n')
        for row in csv.DictReader(source):
            f.write(','.join(row[k] for k in ('stamp_ns', 'gx', 'gy', 'gz', 'ax', 'ay', 'az'))+'\n')
    (out/'Input.json').write_text(json.dumps(dict(dataset=str(data), stereo_pairs=len(exposures),
        timestamps='shift applied once at DECXIN export; zero OKVIS delay', imu_axes='unchanged',
        T_imu_left_camera=Tbc.tolist(), T_imu_right_camera=(Tbc @ offset).tolist(),
        pose_output='OKVIS T_world_IMU; multiply T_imu_left_camera before comparing optical camera trajectories'), indent=2)+'\n')


if __name__ == '__main__':
    main()
