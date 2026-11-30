"""Hash-independent geometry for one frozen reference-to-dense registration.

Both trajectories must describe the same camera optical frame using camera-to-
world TUM poses. The reference is metric; a Sim3 dense trajectory may use
arbitrary units. All positional fitting/gates/reports use reference metres.
A similarity's scale acts on positions only, never on camera orientations.
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class SimilarityTransform:
    scale: float
    rotation: np.ndarray
    translation: np.ndarray

    def __post_init__(self):
        r, t = np.asarray(self.rotation, float), np.asarray(self.translation, float)
        if (not np.isfinite(self.scale) or self.scale <= 0 or r.shape != (3, 3)
                or t.shape != (3,) or not np.isfinite(r).all() or not np.isfinite(t).all()
                or not np.allclose(r.T @ r, np.eye(3), atol=1e-7)
                or abs(np.linalg.det(r)-1) > 1e-7):
            raise ValueError('Similarity requires positive scale and a finite proper rotation')
        object.__setattr__(self, 'rotation', r.copy())
        object.__setattr__(self, 'translation', t.copy())

    def transform_positions(self, positions):
        return self.scale*np.asarray(positions) @ self.rotation.T + self.translation

    def inverse_positions(self, positions):
        return (np.asarray(positions)-self.translation) @ self.rotation/self.scale

    def transform_rotations(self, rotations):
        return self.rotation @ np.asarray(rotations)

    def inverse_rotations(self, rotations):
        return self.rotation.T @ np.asarray(rotations)

    def inverse(self):
        return SimilarityTransform(1/self.scale, self.rotation.T,
                                   -self.rotation.T @ self.translation/self.scale)

    def as_dict(self):
        return {'direction': 'p_dense = scale * R_dense_reference * p_reference + t_dense_reference',
                'scale': float(self.scale), 'rotation': self.rotation.tolist(),
                'translation': self.translation.tolist()}

    @classmethod
    def from_dict(cls, value):
        return cls(float(value['scale']), value['rotation'], value['translation'])


@dataclass(frozen=True)
class Trajectory:
    stamp_ns: np.ndarray
    camera_to_world: np.ndarray

    def __post_init__(self):
        stamps = np.asarray(self.stamp_ns, dtype=np.int64)
        poses = np.asarray(self.camera_to_world, dtype=float)
        if (stamps.ndim != 1 or not len(stamps) or poses.shape != (len(stamps), 4, 4)
                or np.any(np.diff(stamps) <= 0) or not np.isfinite(poses).all()
                or not np.allclose(poses[:, 3], [0, 0, 0, 1], atol=1e-8)
                or not np.allclose(np.swapaxes(poses[:, :3, :3], -1, -2) @ poses[:, :3, :3], np.eye(3), atol=1e-7)
                or not np.allclose(np.linalg.det(poses[:, :3, :3]), 1, atol=1e-7)):
            raise ValueError('Trajectory needs increasing timestamps and finite rigid camera poses')
        object.__setattr__(self, 'stamp_ns', stamps.copy())
        object.__setattr__(self, 'camera_to_world', poses.copy())


def load_tum(path):
    stamps, poses = [], []
    for number, line in enumerate(Path(path).read_text().splitlines(), 1):
        if not line.strip() or line.lstrip().startswith('#'):
            continue
        fields = line.split()
        if len(fields) != 8:
            raise ValueError(f'{path}:{number}: expected timestamp XYZ quaternion XYZW')
        stamp = int(Decimal(fields[0])*Decimal(10**9))
        values = np.asarray([float(v) for v in fields[1:]])
        if not np.isfinite(values).all() or abs(np.linalg.norm(values[3:])-1) > .01:
            raise ValueError(f'{path}:{number}: nonfinite pose or non-unit quaternion')
        pose = np.eye(4)
        pose[:3, 3], pose[:3, :3] = values[:3], Rotation.from_quat(values[3:]).as_matrix()
        stamps.append(stamp)
        poses.append(pose)
    if not stamps or any(b <= a for a, b in zip(stamps, stamps[1:])):
        raise ValueError('Trajectory must have unique, strictly increasing timestamps')
    return Trajectory(np.asarray(stamps, dtype=np.int64), np.asarray(poses))


def match_poses(reference, dense, tolerance_s=.01):
    """Nearest timestamp pairs, globally ordered by distance, with no reuse."""
    if tolerance_s < 0 or not np.isfinite(tolerance_s):
        raise ValueError('Invalid timestamp tolerance')
    limit = round(tolerance_s*1e9)
    candidates = []
    for i, stamp in enumerate(reference.stamp_ns):
        where = np.searchsorted(dense.stamp_ns, stamp)
        for j in (where-1, where):
            if 0 <= j < len(dense.stamp_ns):
                difference = abs(int(dense.stamp_ns[j])-int(stamp))
                if difference <= limit:
                    candidates.append((difference, i, int(j)))
    selected, used_reference, used_dense = [], set(), set()
    for difference, i, j in sorted(candidates):
        if i not in used_reference and j not in used_dense:
            selected.append((i, j))
            used_reference.add(i)
            used_dense.add(j)
    return np.asarray(sorted(selected), dtype=np.int64).reshape(-1, 2)


def _rotation_mean(rotations):
    u, _, vt = np.linalg.svd(np.sum(rotations, axis=0))
    return u @ np.diag([1., 1., np.linalg.det(u @ vt)]) @ vt


def _errors(transform, source, target):
    # Keep residual vector axes in the dense world orientation as before, but
    # express lengths in reference metres even for arbitrary monocular units.
    delta = (transform.transform_positions(source[:, :3, 3])-target[:, :3, 3])/transform.scale
    predicted = transform.transform_rotations(source[:, :3, :3])
    angles = np.degrees(np.linalg.norm(Rotation.from_matrix(
        np.swapaxes(target[:, :3, :3], -1, -2) @ predicted).as_rotvec(), axis=1))
    return delta, np.linalg.norm(delta, axis=1), angles


def _statistics(values):
    return {'count': len(values), 'rmse': float(np.sqrt(np.mean(values**2))),
            'median': float(np.median(values)), 'p95': float(np.percentile(values, 95)),
            'max': float(np.max(values))}


def _fit(source, target, similarity, position_gate, orientation_gate, seed):
    x, y = source[:, :3, 3], target[:, :3, 3]
    rotations = target[:, :3, :3] @ np.swapaxes(source[:, :3, :3], -1, -2)
    rng = np.random.default_rng(seed)
    choices = [np.arange(len(x))] + [rng.choice(len(x), 2, replace=False) for _ in range(192)]
    best, best_inliers, best_score = None, None, (-1, -float('inf'))
    for indices in choices:
        rotation = _rotation_mean(rotations[indices])
        scale = 1.
        if similarity:
            centered_x = x[indices]-np.mean(x[indices], axis=0)
            centered_y = y[indices]-np.mean(y[indices], axis=0)
            denominator = np.sum(centered_x**2)
            if denominator < .0025:
                continue
            scale = float(np.sum((centered_x @ rotation.T)*centered_y)/denominator)
            if not .1 <= scale <= 10:
                continue
        translation = np.median(y-scale*x @ rotation.T, axis=0)
        candidate = SimilarityTransform(scale, rotation, translation)
        _, position, angle = _errors(candidate, source, target)
        inliers = (position <= position_gate) & (angle <= orientation_gate)
        score = (int(inliers.sum()), -float(np.minimum(position/position_gate, 1).sum()
                                           + np.minimum(angle/orientation_gate, 1).sum()))
        if score > best_score:
            best, best_inliers, best_score = candidate, inliers, score
    if best is None or best_inliers.sum() < 3:
        raise ValueError('Insufficient pose consensus for a fixed registration')
    for _ in range(3):
        initial = best
        a, b = source[best_inliers], target[best_inliers]
        def transform(parameters):
            rotation = Rotation.from_rotvec(parameters[:3]).as_matrix() @ initial.rotation
            if similarity:
                # Optimize inverse translation in reference metres and a scale
                # ratio. Rescaling every dense position then leaves parameter
                # magnitudes and the objective identical. The fixed source
                # positions prevent inflating scale from shrinking both sides
                # of the residual toward zero.
                scale = initial.scale*float(np.exp(parameters[6]))
                translation = -scale*rotation @ parameters[3:6]
            else:
                scale, translation = 1., parameters[3:6]
            return SimilarityTransform(scale, rotation, translation)
        def residual(parameters):
            candidate = transform(parameters)
            if similarity:
                position = (a[:, :3, 3]-candidate.inverse_positions(b[:, :3, 3]))/position_gate
            else:
                position = (candidate.transform_positions(a[:, :3, 3])-b[:, :3, 3])/position_gate
            rotation = Rotation.from_matrix(np.swapaxes(b[:, :3, :3], -1, -2)
                @ candidate.transform_rotations(a[:, :3, :3])).as_rotvec()/np.radians(orientation_gate)
            return np.concatenate((position.ravel(), rotation.ravel()))
        initial_parameters = np.r_[np.zeros(3), initial.inverse().translation if similarity else initial.translation,
                                   [0.] if similarity else []]
        solution = least_squares(residual, initial_parameters, loss='soft_l1', max_nfev=100)
        best = transform(solution.x)
        _, position, angle = _errors(best, source, target)
        updated = (position <= position_gate) & (angle <= orientation_gate)
        if updated.sum() < 3:
            raise ValueError('Refinement lost pose consensus')
        if np.array_equal(updated, best_inliers):
            break
        best_inliers = updated
    return best, best_inliers


def estimate_registration(reference, dense, *, similarity=False, identity=False,
                          timestamp_tolerance_s=.01, minimum_matches=20,
                          position_inlier_m=.15, orientation_inlier_degrees=4.,
                          minimum_training_inlier_fraction=.8, position_rmse_m=.08,
                          position_p95_m=.12, position_max_m=.25,
                          orientation_p95_degrees=3., orientation_max_degrees=6.,
                          segment_bias_m=.08, segments=4, seed=73):
    """Fit on 80% of timestamp pairs; gate the untouched 20% across time segments.

    Returns an auditable report even when a fit fails quality gates. A caller
    must require ``accepted`` before using the transform. Severe degeneracy or
    malformed input raises ValueError. Orientation constraints resolve rotation
    even for straight-line camera trajectories. Scale still needs translation.
    """
    limits = [position_inlier_m, orientation_inlier_degrees, position_rmse_m,
              position_p95_m, position_max_m, orientation_p95_degrees,
              orientation_max_degrees, segment_bias_m]
    if any(not np.isfinite(value) or value <= 0 for value in limits):
        raise ValueError('All registration error limits must be positive and finite')
    if not 0 < minimum_training_inlier_fraction <= 1:
        raise ValueError('Invalid training consensus requirement')
    pairs = match_poses(reference, dense, timestamp_tolerance_s)
    if len(pairs) < minimum_matches or minimum_matches < 5*segments or segments < 1:
        raise ValueError('Need enough timestamp pairs for independent temporal validation segments')
    source, target = reference.camera_to_world[pairs[:, 0]], dense.camera_to_world[pairs[:, 1]]
    holdout = np.arange(len(pairs)) % 5 == 2
    if identity:
        if similarity or len(pairs) != len(reference.stamp_ns) or len(pairs) != len(dense.stamp_ns):
            raise ValueError('Identity verification requires complete corresponding frozen camera trajectories')
        transform = SimilarityTransform(1., np.eye(3), np.zeros(3))
        _, position, angle = _errors(transform, source, target)
        if position.max() > 1e-6 or angle.max() > 1e-4:
            raise ValueError('Frozen camera poses do not verify an identity registration')
        training_inliers = np.ones((~holdout).sum(), bool)
    else:
        if similarity and np.max(np.linalg.norm(source[:, :3, 3]-source[0, :3, 3], axis=1)) < .25:
            raise ValueError('Sim3 scale is unobservable with less than 25 cm trajectory motion')
        transform, training_inliers = _fit(source[~holdout], target[~holdout], similarity,
                                          position_inlier_m, orientation_inlier_degrees, seed)
    delta, position, angle = _errors(transform, source, target)
    validation_position, validation_angle = position[holdout], angle[holdout]
    position_stats, angle_stats = _statistics(validation_position), _statistics(validation_angle)
    gates = {'minimum_training_inlier_fraction': minimum_training_inlier_fraction,
             'heldout_position_rmse_m': position_rmse_m, 'heldout_position_p95_m': position_p95_m,
             'heldout_position_max_m': position_max_m, 'heldout_orientation_p95_degrees': orientation_p95_degrees,
             'heldout_orientation_max_degrees': orientation_max_degrees, 'maximum_segment_bias_m': segment_bias_m}
    failures = []
    if np.mean(training_inliers) < minimum_training_inlier_fraction:
        failures.append('insufficient_training_consensus')
    for metric, maximum in [('rmse', position_rmse_m), ('p95', position_p95_m), ('max', position_max_m)]:
        if position_stats[metric] > maximum:
            failures.append('heldout_position_'+metric)
    for metric, maximum in [('p95', orientation_p95_degrees), ('max', orientation_max_degrees)]:
        if angle_stats[metric] > maximum:
            failures.append('heldout_orientation_'+metric)
    segment_reports = []
    for number, indices in enumerate(np.array_split(np.arange(len(pairs)), segments)):
        held = indices[holdout[indices]]
        if not len(held):
            raise ValueError('A temporal segment has no independent held-out pairs')
        bias = np.median(delta[held], axis=0)
        segment_reports.append({'segment': number, 'first_reference_stamp_ns': int(reference.stamp_ns[pairs[indices[0], 0]]),
            'last_reference_stamp_ns': int(reference.stamp_ns[pairs[indices[-1], 0]]),
            'heldout_position_m': _statistics(position[held]), 'heldout_orientation_degrees': _statistics(angle[held]),
            'heldout_median_position_residual_vector_m': bias.tolist(), 'heldout_position_bias_m': float(np.linalg.norm(bias))})
        if np.linalg.norm(bias) > segment_bias_m:
            failures.append(f'segment_{number}_nonuniform_drift')
    return {'version': 1, 'accepted': not failures, 'rejection_reasons': failures,
            'model': 'Sim3' if similarity else 'SE3', 'identity_verified': identity,
            'transform': transform.as_dict(), 'camera_convention': 'T_world_left_rectified_optical; TUM XYZ quaternion XYZW',
            'orientation_rule': 'R_dense_camera = R_dense_reference * R_reference_camera; never scale a quaternion',
            'position_error_units': 'reference_metres',
            'position_error_rule': 'norm(predicted_dense_position - observed_dense_position) / fitted_scale',
            'position_residual_vector_axes': 'dense world axes, expressed in reference metres',
            'timestamp_tolerance_s': timestamp_tolerance_s, 'matched_pairs': len(pairs),
            'unmatched_reference_poses': len(reference.stamp_ns)-len(pairs), 'unmatched_dense_poses': len(dense.stamp_ns)-len(pairs),
            'training_pairs': int((~holdout).sum()), 'training_inliers': int(training_inliers.sum()),
            'training_inlier_fraction': float(np.mean(training_inliers)),
            'training_position_m': _statistics(position[~holdout]), 'training_orientation_degrees': _statistics(angle[~holdout]),
            'heldout_pairs': int(holdout.sum()), 'heldout_position_m': position_stats,
            'heldout_orientation_degrees': angle_stats, 'segments': segment_reports, 'acceptance_gates': gates,
            'matches': [{'reference_stamp_ns': int(reference.stamp_ns[i]), 'dense_stamp_ns': int(dense.stamp_ns[j]),
                         'time_difference_s': (int(dense.stamp_ns[j])-int(reference.stamp_ns[i]))*1e-9,
                         'heldout': bool(holdout[k]), 'position_error_m': float(position[k]),
                         'orientation_error_degrees': float(angle[k])} for k, (i, j) in enumerate(pairs)],
            'accuracy_scope': 'Consistency between the supplied camera trajectories, not independent geographic ground truth'}
