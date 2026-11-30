#!/usr/bin/env python3
"""Register a frozen dense map to an immutable sparse atlas using camera poses."""
import argparse
import hashlib
import json
from pathlib import Path

from registration import estimate_registration, load_tum


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference-trajectory', type=Path, required=True, help='Reference camera-to-world optical TUM poses')
    parser.add_argument('--dense-trajectory', type=Path, required=True, help='Dense mapper camera-to-world poses for the same optical camera')
    parser.add_argument('--atlas', type=Path, required=True)
    parser.add_argument('--dense-ply', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--sim3', action='store_true', help='Estimate uniform scale; default fixes metric stereo scale to1')
    mode.add_argument('--verify-identity', action='store_true', help='Require complete, numerically identical frozen camera poses')
    parser.add_argument('--timestamp-tolerance', type=float, default=.01)
    parser.add_argument('--position-rmse', type=float, default=.08)
    parser.add_argument('--position-p95', type=float, default=.12)
    parser.add_argument('--position-max', type=float, default=.25)
    parser.add_argument('--orientation-p95', type=float, default=3.)
    parser.add_argument('--orientation-max', type=float, default=6.)
    parser.add_argument('--segment-bias', type=float, default=.08)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError('Registration report must be new; existing registration is immutable')
    inputs = {name: {'path': str(getattr(args, name).resolve()), 'sha256': sha256(getattr(args, name))}
              for name in ('reference_trajectory', 'dense_trajectory', 'atlas', 'dense_ply')}
    report = estimate_registration(load_tum(args.reference_trajectory), load_tum(args.dense_trajectory),
        similarity=args.sim3, identity=args.verify_identity, timestamp_tolerance_s=args.timestamp_tolerance,
        position_rmse_m=args.position_rmse, position_p95_m=args.position_p95, position_max_m=args.position_max,
        orientation_p95_degrees=args.orientation_p95, orientation_max_degrees=args.orientation_max,
        segment_bias_m=args.segment_bias)
    # Detect concurrent replacement of the atlas, PLY or trajectories while fitting.
    if any(sha256(Path(item['path'])) != item['sha256'] for item in inputs.values()):
        raise ValueError('An input changed during registration')
    report['inputs'] = inputs
    report['atlas_sha256'] = inputs['atlas']['sha256']
    report['dense_ply_sha256'] = inputs['dense_ply']['sha256']
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        stream.write(json.dumps(report, indent=2)+'\n')
    print(json.dumps({key: report[key] for key in ('accepted', 'rejection_reasons', 'model', 'transform',
        'matched_pairs', 'heldout_position_m', 'heldout_orientation_degrees')}, indent=2))
    raise SystemExit(0 if report['accepted'] else 2)


if __name__ == '__main__':
    main()
