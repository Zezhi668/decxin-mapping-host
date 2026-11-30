#!/usr/bin/env python3
"""Run the pinned official gsplat MCMC trainer with frozen native stereo poses."""
import argparse
from dataclasses import asdict
import importlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
import types

import cv2
import numpy as np

from prepare_dataset import sha256, save_json


def export_checkpoint(checkpoint, output):
    import torch
    from plyfile import PlyData, PlyElement
    state = torch.load(checkpoint, map_location='cpu')['splats']
    state = {k: v.detach().float().numpy() for k, v in state.items()}
    if any(not np.isfinite(v).all() for v in state.values()):
        raise ValueError('Nonfinite trained Gaussian parameters')
    xyz, dc = state['means'], state['sh0'][:, 0]
    rest = state['shN'].transpose(0, 2, 1).reshape(len(xyz), -1)
    arrays = [xyz, np.zeros_like(xyz), dc, rest, state['opacities'][:, None], state['scales'], state['quats']]
    names = ['x', 'y', 'z', 'nx', 'ny', 'nz']+['f_dc_'+str(i) for i in range(3)]
    names += ['f_rest_'+str(i) for i in range(rest.shape[1])]
    names += ['opacity']+['scale_'+str(i) for i in range(3)]+['rot_'+str(i) for i in range(4)]
    packed = np.concatenate(arrays, axis=1).astype('<f4')
    vertices = np.empty(len(xyz), dtype=[(n, '<f4') for n in names])
    for i, name in enumerate(names):
        vertices[name] = packed[:, i]
    PlyData([PlyElement.describe(vertices, 'vertex')], text=False, byte_order='<').write(output)
    return len(xyz)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('dataset', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--repo', type=Path, required=True)
    p.add_argument('--steps', type=int, default=30000)
    p.add_argument('--cap', type=int, default=2000000)
    p.add_argument('--stereo-depth-weight', type=float, default=0.)
    p.add_argument('--metric-hyperparameters', action='store_true',
        help='Express covariance-driven MCMC noise and scale regularization in metric scene units')
    a = p.parse_args()
    dataset, output, repo = a.dataset.resolve(), a.output.resolve(), a.repo.resolve()
    if output.exists() or a.steps < 1 or not 1000 <= a.cap <= 4000000:
        raise ValueError('Require a new run directory and valid step/Gaussian budget')
    selection = json.loads((dataset/'selection.json').read_text())
    review = json.loads((dataset/'DatasetReview.json').read_text())
    native = Path(selection['native_run'])
    if (sha256(native/'Map.osa') != selection['atlas_sha256']
            or sha256(dataset/'InputKeyFrameTrajectory.txt') != selection['trajectory_sha256']
            or sha256(dataset/'selection.json') != review['selection_sha256']):
        raise ValueError('Frozen atlas/trajectory/selection provenance changed')
    import subprocess
    revision = subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip()
    if revision != '4d3a3b69db4de0326f983ccf7b7b255271a17b01':
        raise ValueError('Expected the pinned official gsplat v1.4.0 revision')
    import torch
    import gsplat
    if gsplat.__version__ != '1.4.0':
        raise ValueError('Use the isolated gsplat 1.4.0 environment')
    torch.set_num_threads(4); cv2.setNumThreads(1)
    # Replace only the official COLMAP input module. Keep its optimizer, renderer,
    # loss, MCMC strategy and evaluation implementation intact.
    import mcmc_dataset
    inputs = types.ModuleType('datasets.colmap')
    inputs.Parser, inputs.Dataset = mcmc_dataset.Parser, mcmc_dataset.Dataset
    sys.modules['datasets.colmap'] = inputs
    sys.path.insert(0, str(repo/'examples'))
    trainer = importlib.import_module('simple_trainer')
    from gsplat.strategy import MCMCStrategy
    output.mkdir(parents=True)
    for source, dest in [(dataset/'InputKeyFrameTrajectory.txt', 'InputKeyFrameTrajectory.txt'),
                         (native/'InputManifest.json', 'ORB_InputManifest.json'),
                         (dataset/'selection.json', 'Selection.json'),
                         (dataset/'DatasetReview.json', 'DatasetReview.json')]:
        shutil.copyfile(source, output/dest)
    cfg = trainer.Config(disable_viewer=True, data_dir=str(dataset), data_factor=1,
        normalize_world_space=False, result_dir=str(output/'training'), max_steps=a.steps,
        save_steps=sorted(set([min(7000, a.steps), a.steps])),
        eval_steps=sorted(set([min(7000, a.steps), a.steps])),
        strategy=MCMCStrategy(cap_max=a.cap, verbose=True), init_opa=.5, init_scale=.1,
        opacity_reg=.01, scale_reg=.01, packed=False, pose_opt=False, app_opt=False,
        use_bilateral_grid=False, depth_loss=a.stereo_depth_weight>0, depth_lambda=a.stereo_depth_weight)
    if not 0 <= a.stereo_depth_weight <= 1.:
        raise ValueError('Stereo disparity-loss weight must be between 0 and 1')
    if a.metric_hyperparameters:
        cameras = np.stack([f['Twc_cv'] for f in selection['frames']])[:, :3, 3]
        radius = max(.01, float(np.max(np.linalg.norm(cameras-cameras.mean(axis=0), axis=1))))
        # Upstream injects covariance * (position_lr * noise_lr). Scaling a
        # normalized scene by r multiplies covariance by r^2 and position_lr
        # by r. Compensate noise_lr by r^-2 to preserve physical perturbations.
        cfg.strategy.noise_lr /= radius**2
        cfg.scale_reg /= radius
    trainer.cfg = cfg
    config_path = output/'GaussianConfig.json'
    save_json(config_path, dict(official_revision=revision, adapter='Frozen metric stereo input only',
        config=asdict(cfg), native_frame=selection['native_frame'], world_transform=np.eye(4).tolist()))
    runner = trainer.Runner(0, 0, 1, cfg)
    if cfg.depth_loss:
        save_json(output/'StereoSupervision.json', dict(training_views=len(runner.trainset),
            samples_per_view=2048, stereo_only_views=runner.trainset.stereo_only_depth_views,
            policy='Use temporally validated depth where available; otherwise left/right-consistent raw stereo. No heldout views.'))
    # No synthetic fly-through evaluation; validation uses real withheld cameras.
    runner.render_traj = lambda *unused, **kwargs: None
    verification = dict(pose_frame_consistent=True, post_training_checked=False,
        max_camera_matrix_difference=runner.parser.max_camera_matrix_difference, world_scale=1.,
        atlas_sha256=selection['atlas_sha256'], trajectory_sha256=selection['trajectory_sha256'])
    save_json(output/'FrameVerification.json', verification)
    before = runner.parser.camtoworlds.copy()
    started = time.monotonic()
    runner.train()
    if not np.array_equal(before, runner.parser.camtoworlds) or sha256(native/'Map.osa') != selection['atlas_sha256']:
        raise ValueError('Training changed reference cameras or atlas')
    verification['post_training_checked'] = True
    save_json(output/'FrameVerification.json', verification)
    checkpoint = output/'training/ckpts'/f'ckpt_{a.steps-1}_rank0.pt'
    count = export_checkpoint(checkpoint, output/'point_cloud.ply')
    runner.writer.close()
    save_json(output/'RunStatus.json', dict(mapper='gsplat-MCMC', gaussian_trained=True,
        gaussian_iterations=a.steps, input_keyframes=selection['selected_keyframes'],
        reference_keyframes=selection['reference_keyframes'], gaussians=count,
        pose_source='final_ORB_SLAM3_stereo_imu_keyframes', frame=selection['native_frame'],
        pose_optimization=False, config_path=str(config_path), dataset=str(dataset),
        checkpoint=str(checkpoint), seed=42, official_revision=revision,
        gaussian_cap=a.cap, training_elapsed_s=time.monotonic()-started))
    status = json.loads((output/'RunStatus.json').read_text())
    status.update(stereo_depth_weight=a.stereo_depth_weight,
        metric_hyperparameters=a.metric_hyperparameters,
        depth_supervision='2048 validated stereo samples per training view; no heldout samples' if cfg.depth_loss else None)
    save_json(output/'RunStatus.json', status)


if __name__ == '__main__':
    main()
