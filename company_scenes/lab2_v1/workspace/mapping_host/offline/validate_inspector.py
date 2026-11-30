#!/usr/bin/env python3
"""Check real browser-map loading preserves native poses and rejects mixed references."""
import argparse
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from view_reference import load_scene


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('bundle', type=Path)
    p.add_argument('--report', type=Path, required=True)
    a = p.parse_args()
    bundle = a.bundle.resolve()
    splats, poses, _, frame, atlas = load_scene(bundle)
    original = np.loadtxt(bundle/'poses/keyframes.txt')[:, 1:4]
    np.testing.assert_allclose(poses, original, atol=1e-10, rtol=0)
    count = len(splats['centers'])
    del splats
    with tempfile.TemporaryDirectory() as directory:
        temporary = Path(directory)
        (temporary/'gaussian').mkdir()
        (temporary/'poses').mkdir()
        # Symlinks keep this counterfactual test small; files remain unchanged.
        os.symlink(bundle/'gaussian/point_cloud.ply', temporary/'gaussian/point_cloud.ply')
        os.symlink(bundle/'poses/keyframes.txt', temporary/'poses/keyframes.txt')
        manifest = json.loads((bundle/'reference_bundle.json').read_text())
        manifest['artifacts']['gaussian/point_cloud.ply']['sha256'] = 'wrong hash'
        (temporary/'reference_bundle.json').write_text(json.dumps(manifest))
        try:
            load_scene(temporary)
        except ValueError:
            rejected_hash = True
        else:
            raise AssertionError('Mixed Gaussian map was accepted')
        wrong_frame = temporary/'wrong_frame.json'
        wrong_frame.write_text(json.dumps({'map_id': 'another atlas', 'T_local_native_map': np.eye(4).tolist()}))
        try:
            load_scene(bundle, wrong_frame)
        except ValueError:
            rejected_frame = True
        else:
            raise AssertionError('Manual frame from another atlas was accepted')
    report = {'native_pose_preserved': True, 'gaussians': count, 'recorded_cameras': len(poses),
              'native_frame': frame, 'atlas_sha256': atlas, 'mixed_gaussian_hash_rejected': rejected_hash,
              'different_manual_frame_rejected': rejected_frame, 'live_localization_validated': False}
    a.report.parent.mkdir(parents=True, exist_ok=True)
    a.report.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
