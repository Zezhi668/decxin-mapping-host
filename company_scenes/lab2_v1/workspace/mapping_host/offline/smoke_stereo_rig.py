#!/usr/bin/env python3
"""Small real-CUDA renderer/rig-gradient and checkpoint-continuation exercise."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np

from geometry import CV_FROM_GL, right_camera
from prepare_dataset import save_json, sha256, write_ply


def rgb_camera_gradient(config_path, checkpoint_path):
    """Prove RGB pixels alone reach pose parameters through gsplat viewmats."""
    cuda_home = os.environ.setdefault('CUDA_HOME', '/usr/local/cuda-11.8')
    os.environ['PATH'] = str(Path(cuda_home)/'bin')+os.pathsep+os.environ.get('PATH', '')
    os.environ.setdefault('MAX_JOBS', '2')
    import torch
    import yaml
    cfg = yaml.load(Path(config_path).read_text(), Loader=yaml.Loader)
    pipeline = cfg.pipeline.setup(device='cuda', test_mode='val', world_size=1, local_rank=0)
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    pipeline.load_pipeline(checkpoint['pipeline'], checkpoint['step'])
    pipeline.model.update_to_step(checkpoint['step'])
    pipeline.train()
    pipeline.datamanager.train_unseen_cameras = [2]  # First nonfixed training pair.
    camera, batch = pipeline.datamanager.next_train(checkpoint['step'])
    outputs = pipeline.model.get_outputs(camera)
    rgb_loss = (outputs['rgb']-pipeline.model.get_gt_img(batch['image'])).abs().mean()
    gradient, = torch.autograd.grad(rgb_loss, pipeline.model.stereo_rig.delta)
    translation = float(gradient[:, :3].norm())
    rotation = float(gradient[:, 3:].norm())
    assert torch.isfinite(gradient).all() and translation > 1e-8 and rotation > 1e-8
    return dict(rgb_only_translation_gradient_norm=translation,
                rgb_only_rotation_gradient_norm=rotation, auxiliary_losses_used=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    root = args.directory.resolve()
    root.mkdir(parents=True, exist_ok=False)
    data, native = root/'dataset', root/'native'
    (data/'images').mkdir(parents=True)
    native.mkdir()
    (native/'Map.osa').write_bytes(b'RIG CUDA FIXTURE ONLY')
    (native/'InputManifest.json').write_text('{}')
    frames, train, val, trajectory = [], [], [], []
    def colors(x, y):
        return np.stack((.5+.35*np.sin(8*x), .5+.35*np.cos(7*y), .5+.25*np.sin(6*(x+y))), -1)
    v, u = np.indices((64, 64))
    for index in range(4):
        pose = np.eye(4)
        pose[0, 3] = .03*index
        trajectory.append(f'{index+1} {pose[0, 3]} 0 0 0 0 0 1\n')
        for side in ('left', 'right'):
            name = f'{index:06d}_{side}'
            camera = pose if side == 'left' else right_camera(pose, .065)
            x, y = (u-32)/60*2+camera[0, 3], (v-32)/60*2
            image = (colors(x, y).clip(0, 1)*255).astype(np.uint8)
            cv2.imwrite(str(data/'images'/(name+'.png')), image[..., ::-1])
            np.save(data/(name+'.npy'), np.full((64, 64), 2., np.float32))
            wrong = camera.copy()
            if index == 2:
                wrong[0, 3] += .012
            frame = dict(file_path='images/'+name+'.png', depth_file_path=name+'.npy',
                transform_matrix=(wrong @ CV_FROM_GL).tolist(), timestamp_ns=(index+1)*1_000_000_000,
                stereo_side=side)
            frames.append(frame)
            (val if index == 1 else train).append(frame['file_path'])
    (data/'InputKeyFrameTrajectory.txt').write_text(''.join(trajectory))
    y, x = np.mgrid[-1.1:1.1:28j, -1.1:1.1:28j]
    xyz = np.stack((x.ravel(), y.ravel(), np.full(x.size, 2.)), -1)
    write_ply(data/'seed_points.ply', xyz, (colors(x.ravel(), y.ravel())*255).astype(np.uint8))
    selection = dict(native_run=str(native), atlas_sha256=sha256(native/'Map.osa'),
        trajectory_sha256=sha256(data/'InputKeyFrameTrajectory.txt'), native_frame='synthetic_only',
        selected_keyframes=4, reference_keyframes=4, baseline_m=.065)
    save_json(data/'selection.json', selection)
    save_json(data/'DatasetReview.json', dict(selection_sha256=sha256(data/'selection.json'), scene_scale=3.))
    save_json(data/'transforms.json', dict(w=64, h=64, fl_x=60., fl_y=60., cx=32., cy=32.,
        camera_model='OPENCV', k1=0., k2=0., p1=0., p2=0., orientation_override='none',
        applied_transform=np.eye(4)[:3].tolist(), applied_scale=1., ply_file_path='seed_points.ply',
        frames=frames, train_filenames=train, val_filenames=val, test_filenames=val))
    script = Path(__file__).with_name('train_offline.py')
    common = ['--profile', 'constrained', '--gaussian-target', '2000', '--save-every', '10',
              '--eval-every', '10', '--optimize-stereo-rig']
    subprocess.run([sys.executable, str(script), str(data), str(root/'training'), '--steps', '10', *common], check=True)
    import torch
    before_path = next((root/'training/model/decxin-dn/fixed/nerfstudio_models').glob('*.ckpt'))
    before = torch.load(before_path, map_location='cpu')
    delta = before['pipeline']['_model.stereo_rig.delta'].numpy()
    assert np.linalg.norm(delta[[2, 3], :3]) > 1e-8, 'Renderer failed to differentiate camera translation'
    assert np.linalg.norm(delta[[2, 3], 3:]) > 1e-8, 'Renderer failed to differentiate camera rotation'
    assert np.all(delta[[0, 1]] == 0), 'First or heldout pair was optimized'
    subprocess.run([sys.executable, str(script), str(data), str(root/'resumed'), '--steps', '20', *common,
                    '--resume-directory', str(root/'training')], check=True)
    after_path = next((root/'resumed/model/decxin-dn/fixed/nerfstudio_models').glob('*.ckpt'))
    after = torch.load(after_path, map_location='cpu')
    assert after['step'] == 19, 'Resume did not stop at final total'
    assert np.max(np.abs(after['pipeline']['_model.gauss_params.means'].numpy()
                         - before['pipeline']['_model.gauss_params.means'].numpy())) > 1e-7
    assert sha256(native/'Map.osa') == selection['atlas_sha256']
    report = json.loads((root/'resumed/StereoRigPoseCheck.json').read_text())
    assert report['first_pair_fixed'] and report['heldout_pairs_fixed'] and report['bounds_passed']
    rgb_report = rgb_camera_gradient(root/'resumed/model/decxin-dn/fixed/config.yml', after_path)
    save_json(root/'IntegrationCheck.json', dict(synthetic_only=True, real_cuda_renderer=True,
        translation_gradient=True, rotation_gradient=True, stereo_baseline_preserved=True,
        first_pair_fixed=True, heldout_pairs_fixed=True, atlas_unchanged=True,
        resumed_optimizer_updates_model=True, final_checkpoint_step=after['step'],
        stereo_rig_report=report, **rgb_report))


if __name__ == '__main__':
    main()
