#!/usr/bin/env python3
"""Compare native DN evaluation against its exported PLY across gsplat versions."""
import argparse
import json
from pathlib import Path

import numpy as np

from geometry import CV_FROM_GL
from prepare_dataset import save_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=('capture', 'render'))
    p.add_argument('output', type=Path)
    p.add_argument('--config', type=Path)
    args = p.parse_args()
    import torch
    torch.set_num_threads(4)
    output = args.output.resolve()
    if args.mode == 'capture':
        from nerfstudio.utils.eval_utils import eval_setup
        from nerfstudio.cameras.cameras import Cameras
        from review_offline import export_checkpoint
        output.mkdir(parents=True, exist_ok=False)
        config, pipeline, checkpoint, step = eval_setup(args.config, test_mode='inference')
        model = pipeline.model
        model.eval()
        dataset = Path(config.pipeline.datamanager.data)
        meta = json.loads((dataset/'transforms.json').read_text())
        val = set(meta['val_filenames'])
        frame = next(f for f in meta['frames'] if f['file_path'] in val)
        c2w = np.asarray(frame['transform_matrix'])
        camera = Cameras(camera_to_worlds=torch.tensor(c2w[:3], dtype=torch.float32)[None],
            fx=meta['fl_x'], fy=meta['fl_y'], cx=meta['cx'], cy=meta['cy'],
            width=meta['w'], height=meta['h']).to('cuda')
        with torch.inference_mode():
            native = model.get_outputs(camera)
        K = np.array([[meta['fl_x'], 0, meta['cx']], [0, meta['fl_y'], meta['cy']], [0, 0, 1]], np.float32)
        np.savez_compressed(output/'native.npz', rgb=native['rgb'].detach().cpu().numpy(),
            alpha=native['accumulation'].detach().cpu().numpy(),
            background=native['background'].detach().cpu().numpy(), K=K,
            view=np.linalg.inv(c2w@CV_FROM_GL).astype(np.float32))
        export_checkpoint(checkpoint, output/'point_cloud.ply')
        save_json(output/'Capture.json', dict(config=str(args.config), checkpoint=str(checkpoint),
            step=int(step), frame=frame['file_path'], width=meta['w'], height=meta['h'],
            sh_degree=min(int(model.step)//model.config.sh_degree_interval, model.config.sh_degree),
            rasterize_mode=model.config.rasterize_mode, background_color=model.config.background_color,
            camera_convention='OpenCV w2c in exported native metric frame', exposure_fit=False))
        print(json.dumps(dict(captured=True, output=str(output))))
        return
    from gsplat.rendering import rasterization
    import gsplat
    from review_offline import load_gaussians
    capture = json.loads((output/'Capture.json').read_text())
    reference = np.load(output/'native.npz')
    model = load_gaussians(output/'point_cloud.ply')
    with torch.inference_mode():
        render, alpha, _ = rasterization(**model,
            viewmats=torch.from_numpy(reference['view']).cuda()[None],
            Ks=torch.from_numpy(reference['K']).cuda()[None],
            width=capture['width'], height=capture['height'], packed=True,
            sh_degree=capture['sh_degree'], render_mode='RGB+ED',
            rasterize_mode=capture['rasterize_mode'], near_plane=.01, far_plane=1e10)
    rgb = render[0, ..., :3].cpu().numpy()
    alpha = alpha[0].cpu().numpy()
    matched = np.clip(rgb+(1-alpha)*reference['background'], 0, 1)
    raw_black = np.clip(rgb, 0, 1)
    difference = matched-reference['rgb']
    black_difference = raw_black-reference['rgb']
    score = dict(gsplat_version=gsplat.__version__, maximum_absolute_rgb_error=float(np.abs(difference).max()),
        mean_absolute_rgb_error=float(np.abs(difference).mean()),
        parity_psnr_db=float(-10*np.log10(max(float(np.square(difference).mean()), 1e-16))),
        black_background_mean_error=float(np.abs(black_difference).mean()),
        black_background_psnr_db=float(-10*np.log10(max(float(np.square(black_difference).mean()), 1e-16))),
        maximum_alpha_error=float(np.abs(alpha-reference['alpha']).max()),
        passed=float(np.abs(difference).mean()) < 1e-4 and float(np.abs(difference).max()) < .01,
        capture=capture)
    save_json(output/('Parity-'+gsplat.__version__+'.json'), score)
    print(json.dumps(score, indent=2))
    if not score['passed']:
        raise ValueError('Export/native renderer parity failed; inspect before training or deployment')


if __name__ == '__main__':
    main()
