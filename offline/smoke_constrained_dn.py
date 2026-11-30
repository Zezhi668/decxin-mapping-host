#!/usr/bin/env python3
"""Ten CUDA iterations verify actual constrained RGB/depth optimization."""
import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np

from geometry import CV_FROM_GL, right_camera
from prepare_dataset import save_json, sha256, write_ply


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    root = args.directory.resolve()
    root.mkdir(parents=True, exist_ok=False)
    dataset, native = root/'dataset', root/'native'
    (dataset/'images').mkdir(parents=True)
    native.mkdir()
    (native/'Map.osa').write_bytes(b'Synthetic CUDA test fixture; not a deployable atlas')
    (native/'InputManifest.json').write_text('{}')
    (dataset/'InputKeyFrameTrajectory.txt').write_text('synthetic fixture\n')
    frames, train, heldout = [], [], []
    for index in range(4):
        pose = np.eye(4)
        pose[0, 3] = .02*index
        for side in ('left', 'right'):
            name = f'{index:06d}_{side}'
            image = np.full((64, 64, 3), [40+index*2, 100, 180], np.uint8)
            cv2.imwrite(str(dataset/'images'/(name+'.png')), image)
            np.save(dataset/(name+'.npy'), np.full((64, 64), 2., np.float32))
            camera_pose = pose if side == 'left' else right_camera(pose, .065)
            frame = dict(file_path='images/'+name+'.png', depth_file_path=name+'.npy',
                         transform_matrix=(camera_pose@CV_FROM_GL).tolist())
            frames.append(frame)
            (heldout if index == 1 else train).append(frame['file_path'])
    y, x = np.mgrid[-1.1:1.1:28j, -1.1:1.1:28j]
    xyz = np.stack([x.ravel(), y.ravel(), np.full(x.size, 2.)], -1)
    write_ply(dataset/'seed_points.ply', xyz, np.tile(np.array([180, 100, 40], np.uint8), (len(xyz), 1)))
    selection = dict(native_run=str(native), atlas_sha256=sha256(native/'Map.osa'),
        trajectory_sha256=sha256(dataset/'InputKeyFrameTrajectory.txt'), native_frame='synthetic_only',
        selected_keyframes=4, reference_keyframes=4)
    save_json(dataset/'selection.json', selection)
    save_json(dataset/'DatasetReview.json', dict(selection_sha256=sha256(dataset/'selection.json'), scene_scale=3.))
    save_json(dataset/'transforms.json', dict(w=64, h=64, fl_x=60., fl_y=60., cx=32., cy=32.,
        camera_model='OPENCV', k1=0., k2=0., p1=0., p2=0., orientation_override='none',
        applied_transform=np.eye(4)[:3].tolist(), applied_scale=1., ply_file_path='seed_points.ply',
        frames=frames, train_filenames=train, val_filenames=heldout, test_filenames=heldout))
    from train_offline import main as train_main
    sys.argv = ['train_offline.py', str(dataset), str(root/'training'), '--profile', 'constrained',
                '--steps', '10', '--gaussian-target', '2000', '--save-every', '10', '--eval-every', '10']
    train_main()
    import torch
    checkpoint_path = next((root/'training/model/decxin-dn/fixed/nerfstudio_models').glob('*.ckpt'))
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    parameters = checkpoint['pipeline']
    means = parameters['_model.gauss_params.means'].numpy()
    exposure = parameters['_model.exposure_affine'].numpy()
    assert np.max(np.abs(means-xyz)) > 1e-7, 'Geometry never received an optimization update'
    assert np.max(np.abs(exposure)) > 1e-8, 'Per-view exposure did not receive gradients'
    assert np.all(exposure[0] == 0), 'First exposure gauge changed'
    assert sha256(native/'Map.osa') == selection['atlas_sha256']
    constraint_check = json.loads((root/'training/ConstraintCheck.json').read_text())
    assert constraint_check['passed']
    save_json(root/'IntegrationCheck.json', dict(synthetic_only=True, cuda_iterations=10,
        geometry_optimized=True, rgb_exposure_optimized=True, first_exposure_fixed=True,
        atlas_unchanged=True, scale_bounds=True, aspect_bounds=True))


if __name__ == '__main__':
    main()
