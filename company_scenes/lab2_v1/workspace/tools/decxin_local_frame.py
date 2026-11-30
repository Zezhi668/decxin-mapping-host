#!/usr/bin/env python3
"""Define a persistent right-handed local ENU frame from manual map selections."""
import argparse
import json
from pathlib import Path

import numpy as np


def local_transform(origin, north_point, up):
    origin, north_point, up = [np.asarray(p, dtype=float) for p in (origin, north_point, up)]
    if any(p.shape != (3,) or not np.isfinite(p).all() for p in (origin, north_point, up)):
        raise ValueError('Origin, heading point and up must be finite XYZ vectors')
    if np.linalg.norm(up) < 1e-6:
        raise ValueError('Up direction must be nonzero')
    up = up / np.linalg.norm(up)
    north = north_point-origin
    north -= up * np.dot(north, up)
    if np.linalg.norm(north) < .01:
        raise ValueError('Heading point must be at least 1 cm away in the horizontal plane')
    north /= np.linalg.norm(north)
    east = np.cross(north, up)
    R = np.stack((east, north, up))
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = -R @ origin
    return T


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--origin', type=float, nargs=3, required=True, help='Chosen origin in native map XYZ, metres')
    parser.add_argument('--north-point', type=float, nargs=3, required=True, help='Native point defining chosen +North')
    parser.add_argument('--up', type=float, nargs=3, required=True, help='Native up vector; 0 0 1 for a validated inertial map')
    parser.add_argument('--map-id', required=True, help='Persistent map identifier, ideally atlas SHA256 plus map generation')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    T = local_transform(args.origin, args.north_point, args.up)
    report = {'map_id': args.map_id, 'frame_id': 'local_enu',
              'definition': 'manually chosen origin and heading; not surveyed geographic truth',
              'axes': {'x': 'chosen East', 'y': 'chosen North', 'z': 'Up'},
              'origin_native_m': args.origin, 'north_point_native_m': args.north_point,
              'up_native': args.up, 'T_local_native_map': T.tolist(),
              'transform_convention': 'p_local = R * p_native + t; poses T_local_camera = T_local_native * T_native_camera',
              'external_neu_position': '[local.y, local.x, local.z]; positions only, not a quaternion frame'}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        json.dump(report, stream, indent=2)
        stream.write('\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
