#!/usr/bin/env python3
"""Check masked stereo normals and both pinned gsplat CUDA render interfaces."""
import json
from pathlib import Path

import numpy as np
import torch

from decxin_dn import decxin_dn, measured_normals
from geometry import depth_normals
from gsplat import rasterization, rasterize_gaussians


def main():
    assert torch.cuda.is_available()
    torch.set_num_threads(4)
    cfg = decxin_dn.config
    assert cfg.pipeline.model.camera_optimizer.mode == 'off'
    assert cfg.pipeline.datamanager.dataparser.auto_scale_poses is False
    depth = np.full((48, 64), 2., np.float32)
    depth[8, 8] = 0
    K = np.array([[100., 0, 32], [0, 100., 24], [0, 0, 1.]])
    reference, valid = depth_normals(depth, K)
    normals, mask = measured_normals(torch.from_numpy(depth[..., None]).cuda(), 100., 100., 32., 24.)
    np.testing.assert_allclose(normals.cpu().numpy()[mask.cpu().numpy()], reference[1:-1, 1:-1][valid[1:-1, 1:-1]], atol=1e-6)
    np.testing.assert_array_equal(mask.cpu().numpy(), valid[1:-1, 1:-1])
    parameters = dict(means=torch.tensor([[0., 0., 2.]], device='cuda', requires_grad=True),
         quats=torch.tensor([[1., 0., 0., 0.]], device='cuda', requires_grad=True),
         scales=torch.tensor([[.05, .05, .02]], device='cuda', requires_grad=True),
         opacities=torch.tensor([.9], device='cuda', requires_grad=True),
         colors=torch.tensor([[[1., 0., 0.]]], device='cuda', requires_grad=True))
    render, alpha, info = rasterization(**parameters,
          viewmats=torch.eye(4, device='cuda')[None], Ks=torch.tensor(K, dtype=torch.float32, device='cuda')[None],
          width=64, height=48, sh_degree=0, render_mode='RGB+ED', packed=False, absgrad=True)
    normal = rasterize_gaussians(info['means2d'][0].detach(), info['depths'][0], info['radii'][0],
          info['conics'][0], info['tiles_per_gauss'][0], torch.tensor([[0., 0., 1.]], device='cuda'),
          parameters['opacities'][:, None], 48, 64, 16)
    assert torch.isfinite(render).all() and torch.isfinite(normal).all()
    (render[..., :3].sum()+normal.sum()).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in parameters.values())
    peak = tuple(int(v) for v in np.unravel_index(int(alpha[0, ..., 0].argmax()), (48, 64)))
    assert abs(peak[0]-24) <= 1 and abs(peak[1]-32) <= 1, peak
    result = {'torch': torch.__version__, 'cuda': torch.version.cuda,
              'gpu': torch.cuda.get_device_name(), 'masked_normal_check': True,
              'gsplat_forward_backward': True, 'legacy_normal_render': True, 'projection_peak_yx': peak}
    Path('logs').mkdir(exist_ok=True)
    Path('logs/CUDAValidation.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
