#!/usr/bin/env python3
"""Measure recorded PnP handoff consistency, not physical localization accuracy."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from registration import load_tum


EXACT_TIMESTAMP_TOLERANCE_NS = 2_000
MAXIMUM_SHORT_INTERPOLATION_GAP_NS = 100_000_000
# A reporting floor, not an accuracy acceptance criterion. Even larger subsets
# are same-recording checks and do not establish physical localization accuracy.
MINIMUM_SUBSET_OBSERVATIONS = 3


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def metrics(errors, angles):
    if not len(errors):
        return {name: None for name in (
            'median_m', 'rmse_m', 'p95_m', 'max_m',
            'orientation_median_degrees', 'orientation_p95_degrees')}
    return {
        'median_m': float(np.median(errors)),
        'rmse_m': float(np.sqrt(np.mean(errors**2))),
        'p95_m': float(np.percentile(errors, 95)), 'max_m': float(errors.max()),
        'orientation_median_degrees': float(np.median(angles)),
        'orientation_p95_degrees': float(np.percentile(angles, 95)),
    }


def subset(mask, errors, angles):
    count = int(np.count_nonzero(mask))
    return {
        'observations': count,
        'status': 'available' if count >= MINIMUM_SUBSET_OBSERVATIONS else 'insufficient_observations',
        'minimum_observations_for_summary': MINIMUM_SUBSET_OBSERVATIONS,
        **metrics(errors[mask], angles[mask]),
    }


def assess(replay, trajectory, atlas, expected_hash):
    if digest(atlas) != expected_hash:
        raise ValueError('Reference atlas changed')
    reference = load_tum(trajectory)
    with (replay/'reference_poses.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    if not rows or {r['frame_id'] for r in rows} != {'reference_map_0_0'}:
        raise ValueError('Require poses in the selected single-map reference frame')
    stamps = np.array([int(r['stamp_ns']) for r in rows], dtype=np.int64)
    if len(reference.stamp_ns) < 2:
        raise ValueError('Require at least two reference trajectory poses')
    times = (reference.stamp_ns-reference.stamp_ns[0])*1e-9
    query = (stamps-reference.stamp_ns[0])*1e-9
    if (np.any(np.diff(stamps) <= 0)
            or stamps.min() < reference.stamp_ns[0]-EXACT_TIMESTAMP_TOLERANCE_NS
            or stamps.max() > reference.stamp_ns[-1]+EXACT_TIMESTAMP_TOLERANCE_NS):
        raise ValueError('Pose timestamps are reordered or outside the reference trajectory')
    # Compare near-exact exposures directly to their saved poses. Epoch-scale
    # double timestamps can differ by a few hundred ns between C++/ROS exports.
    right = np.clip(np.searchsorted(reference.stamp_ns, stamps), 0, len(times)-1)
    left = np.maximum(right-1, 0)
    nearest = np.where(np.abs(stamps-reference.stamp_ns[left]) <= np.abs(stamps-reference.stamp_ns[right]), left, right)
    differences = np.abs(stamps-reference.stamp_ns[nearest])
    exact = differences <= EXACT_TIMESTAMP_TOLERANCE_NS
    query = np.clip(query, times[0], times[-1])
    predicted = np.array([[float(r[k]) for k in ('x', 'y', 'z')] for r in rows])
    if not np.isfinite(predicted).all():
        raise ValueError('Nonfinite replay position')
    expected = np.column_stack([np.interp(query, times, reference.camera_to_world[:, i, 3]) for i in range(3)])
    expected[exact] = reference.camera_to_world[nearest[exact], :3, 3]
    errors = np.linalg.norm(predicted-expected, axis=1)
    rotations = Slerp(times, Rotation.from_matrix(reference.camera_to_world[:, :3, :3]))(query).as_matrix()
    rotations[exact] = reference.camera_to_world[nearest[exact], :3, :3]
    observed = Rotation.from_quat([[float(r[k]) for k in ('qx', 'qy', 'qz', 'qw')] for r in rows])
    angle = np.degrees((Rotation.from_matrix(rotations).inv()*observed).magnitude())
    indices = np.clip(np.searchsorted(reference.stamp_ns, stamps), 1, len(times)-1)
    gaps_ns = reference.stamp_ns[indices]-reference.stamp_ns[indices-1]
    gaps_ns[exact] = 0
    short = ~exact & (gaps_ns <= MAXIMUM_SHORT_INTERPOLATION_GAP_NS)
    status = json.loads((replay/'reference_status.json').read_text())
    reasons = {s.get('reference_reason') for s in status if s.get('reference_aligned')}
    return {
        'schema_version': 2, 'independent_ground_truth': False,
        'overall_status': 'descriptive_only',
        'observations': len(rows), **metrics(errors, angle),
        'exact_timestamp_subset': {
            **subset(exact, errors, angle),
            'timestamp_tolerance_ns': EXACT_TIMESTAMP_TOLERANCE_NS,
            'maximum_timestamp_difference_ns': int(differences[exact].max()) if exact.any() else None,
            'method': 'Direct comparison to the nearest saved pose within timestamp tolerance; no interpolation',
        },
        'short_interpolation_subset': {
            **subset(short, errors, angle),
            'maximum_allowed_reference_gap_s': MAXIMUM_SHORT_INTERPOLATION_GAP_NS*1e-9,
            'maximum_reference_gap_s': float(gaps_ns[short].max()*1e-9) if short.any() else None,
            'method': 'Linear translation and SLERP between saved poses; excludes exact-timestamp observations',
        },
        'observations_requiring_long_interpolation': int(np.count_nonzero(~exact & ~short)),
        'maximum_reference_interpolation_gap_s': float(gaps_ns.max()*1e-9),
        'interpolation_warning': bool(np.any(gaps_ns > MAXIMUM_SHORT_INTERPOLATION_GAP_NS)),
        'atlas_hash_unchanged': True, 'atlas_sha256': expected_hash,
        'trajectory_sha256': digest(trajectory),
        'published_only_accepted_absolute_pnp': reasons == {'reference_pnp_absolute'},
        'note': 'All metrics are same-recording consistency, not independent ground truth or live flight validation. Overall errors are descriptive only: long keyframe interpolation gaps can dominate them. Subset availability is a sample-count label, not an accuracy pass; short-gap interpolation still assumes smooth motion',
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('replay', type=Path)
    parser.add_argument('trajectory', type=Path)
    parser.add_argument('atlas', type=Path)
    parser.add_argument('--expected-atlas-sha256', required=True)
    args = parser.parse_args()
    result = assess(args.replay, args.trajectory, args.atlas, args.expected_atlas_sha256)
    with (args.replay/'HandoffConsistency.json').open('x') as stream:
        stream.write(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))
