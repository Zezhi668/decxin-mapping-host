#!/usr/bin/env python3
"""Exercise official CUDA training, MCMC densification and PLY on a tiny fixture.

This is an integration check, not a quality/accuracy result for a real recording.
"""
import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np

from geometry import CV_FROM_GL, right_camera
from prepare_dataset import sha256, save_json, write_ply


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory', type=Path)
    p.add_argument('--repo', type=Path, required=True)
    p.add_argument('--stereo-depth', action='store_true')
    a = p.parse_args()
    root = a.directory.resolve(); root.mkdir(parents=True, exist_ok=False)
    data, native = root/'dataset', root/'native'
    (data/'images').mkdir(parents=True); native.mkdir()
    (native/'Map.osa').write_bytes(b'Synthetic integration fixture; not a deployable ORB atlas')
    (native/'InputManifest.json').write_text('{}')
    (data/'InputKeyFrameTrajectory.txt').write_text('synthetic fixture\n')
    frames, selected, train, val = [], [], [], []
    K = [[60., 0, 32.], [0, 60., 32.], [0, 0, 1.]]
    for i in range(4):
        T = np.eye(4); T[0, 3] = i*.02
        selected.append(dict(id=f'{i:06d}', Twc_cv=T.tolist()))
        for side in ('left', 'right'):
            name = f'images/{i:06d}_{side}.png'
            cv2.imwrite(str(data/name), np.full((64, 64, 3), 128, np.uint8))
            pose = T if side == 'left' else right_camera(T, .065)
            depth_name = f'{i:06d}_{side}_depth.npy'
            np.save(data/depth_name, np.full((64, 64), 2., np.float32))
            frames.append(dict(file_path=name, depth_file_path=depth_name, transform_matrix=(pose @ CV_FROM_GL).tolist()))
            (val if i == 1 else train).append(name)
    y, x = np.mgrid[-.6:.6:12j, -.6:.6:12j]
    xyz = np.stack([x.reshape(-1), y.reshape(-1), np.full(x.size, 2.)], -1)
    write_ply(data/'seed_points.ply', xyz, np.full(xyz.shape, 128, dtype=np.uint8))
    selection = dict(native_run=str(native), frames=selected, baseline_m=.065, K=K,
        atlas_sha256=sha256(native/'Map.osa'), trajectory_sha256=sha256(data/'InputKeyFrameTrajectory.txt'),
        native_frame='synthetic_only', selected_keyframes=4, reference_keyframes=4)
    save_json(data/'selection.json', selection)
    save_json(data/'DatasetReview.json', dict(selection_sha256=sha256(data/'selection.json')))
    save_json(data/'transforms.json', dict(w=64, h=64, fl_x=60., fl_y=60., cx=32., cy=32.,
        frames=frames, train_filenames=train, val_filenames=val))
    from mcmc_dataset import Parser
    parsed = Parser(data)
    if parsed.max_camera_matrix_difference != 0:
        raise AssertionError('Camera frame adapter is inconsistent')
    # A shifted pose or leaked right view must be rejected before GPU training.
    meta = json.loads((data/'transforms.json').read_text())
    meta['frames'][0]['transform_matrix'][0][3] += .01
    save_json(data/'transforms.json', meta)
    try:
        Parser(data)
        raise AssertionError('Recentered reference camera was accepted')
    except ValueError:
        pass
    meta['frames'][0]['transform_matrix'][0][3] -= .01
    save_json(data/'transforms.json', meta)
    from train_mcmc import main as train
    sys.argv = ['train_mcmc.py', str(data), str(root/'run'), '--repo', str(a.repo), '--steps', '701', '--cap', '1000']
    if a.stereo_depth:
        sys.argv += ['--stereo-depth-weight', '.1', '--metric-hyperparameters']
    train()
    status = json.loads((root/'run/RunStatus.json').read_text())
    assert status['gaussians'] > len(xyz), 'MCMC densification was not exercised'
    from review_offline import load_gaussians
    model = load_gaussians(root/'run/point_cloud.ply')
    import torch
    assert model['colors'].shape[1] == 16
    assert torch.isfinite(model['means']).all()
    assert sha256(native/'Map.osa') == selection['atlas_sha256']
    save_json(root/'IntegrationCheck.json', dict(synthetic_only=True, cuda_training=True,
        mcmc_densification=True, gaussian_ply_round_trip=True, frozen_reference=True,
        seed_points=len(xyz), gaussians=status['gaussians']))


if __name__ == '__main__':
    main()
