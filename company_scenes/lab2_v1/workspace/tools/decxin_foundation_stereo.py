#!/usr/bin/env python3
"""Run an installed official FoundationStereo model on a DECXIN exported dataset.

Use its conda environment on the NVIDIA host. No ROS or Open3D imports here.
Outputs full-resolution float32 disparities in pixels, not depth or color maps.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('--repo', type=Path, required=True, help='Official NVlabs/FoundationStereo checkout')
    parser.add_argument('--checkpoint', type=Path, required=True, help='Model .pth beside its cfg.yaml')
    parser.add_argument('--iterations', type=int, default=32)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.iterations <= 0:
        parser.error('iterations must be positive')
    sys.path.insert(0, str(args.repo.resolve()))
    import cv2
    import numpy as np
    import torch
    from omegaconf import OmegaConf
    from core.foundation_stereo import FoundationStereo
    from core.utils.utils import InputPadder

    if not torch.cuda.is_available():
        raise RuntimeError('This command needs NVIDIA CUDA; run it on the RTX host')
    manifest_path = args.dataset/'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    if manifest.get('version') != 1:
        raise ValueError('Unsupported dataset version')
    cfg = OmegaConf.load(args.checkpoint.parent/'cfg.yaml')
    if 'vit_size' not in cfg:
        cfg.vit_size = 'vitl'
    cfg.valid_iters = args.iterations
    model = FoundationStereo(cfg)
    checkpoint = torch.load(str(args.checkpoint), map_location='cpu', weights_only=False)
    model.load_state_dict(checkpoint['model'])
    model = model.cuda().eval()
    args.output.mkdir(parents=True, exist_ok=False)
    camera = manifest['camera']
    for index, frame in enumerate(manifest['frames']):
        images = [cv2.imread(str(args.dataset/side/(frame['key']+'.png'))) for side in ('left', 'right')]
        if any(im is None or im.shape != (camera['height'], camera['width'], 3) for im in images):
            raise ValueError(f'Missing or malformed stereo pair {frame["key"]}')
        tensors = [torch.from_numpy(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)).permute(2, 0, 1)[None].cuda().float()
                   for im in images]
        padder = InputPadder(tensors[0].shape, divis_by=32, force_square=False)
        left, right = padder.pad(*tensors)
        with torch.inference_mode(), torch.cuda.amp.autocast(enabled=True):
            prediction = model.forward(left, right, iters=args.iterations, test_mode=True)
        disparity = padder.unpad(prediction.float()).cpu().numpy().reshape(camera['height'], camera['width'])
        np.save(args.output/(frame['key']+'.npy'), disparity.astype(np.float32), allow_pickle=False)
        print(f'Inferred {index+1}/{len(manifest["frames"])} pairs', flush=True)
    commit = subprocess.run(['git', '-C', str(args.repo), 'rev-parse', 'HEAD'],
                            capture_output=True, text=True, check=False)
    report = {'dataset_manifest_sha256': digest(manifest_path),
              'checkpoint_sha256': digest(args.checkpoint), 'repository_commit': commit.stdout.strip(),
              'iterations': args.iterations, 'units': 'full_resolution_pixels_u_left_minus_u_right',
              'gpu': torch.cuda.get_device_name(), 'frames': len(manifest['frames']),
              'left_right_consistency_checked': False}
    (args.output/'disparity_manifest.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    main()
