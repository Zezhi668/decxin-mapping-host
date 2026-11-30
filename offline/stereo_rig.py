"""Bounded world-frame corrections shared by each calibrated stereo pair.

The left camera center is the rotation pivot. This permits a true shared left
SE(3) action without a rotation about a distant world origin defeating the
translation bound. Held-out pairs and the first pair are immutable.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch


def pairing_metadata(dataset):
    dataset = Path(dataset)
    meta = json.loads((dataset/'transforms.json').read_text())
    selection = json.loads((dataset/'selection.json').read_text())
    train, val = set(meta['train_filenames']), set(meta['val_filenames'])
    if train & val:
        raise ValueError('Training and held-out images overlap')
    pairs = {}
    for frame in meta['frames']:
        stamp, side = int(frame['timestamp_ns']), frame['stereo_side']
        if side not in ('left', 'right') or side in pairs.setdefault(stamp, {}):
            raise ValueError('Ambiguous stereo pairing')
        pairs[stamp][side] = frame
    stamps = sorted(pairs)
    indices = {stamp: i for i, stamp in enumerate(stamps)}
    origins, heldout = [], []
    camera_pairs = {}
    for i, stamp in enumerate(stamps):
        pair = pairs[stamp]
        if set(pair) != {'left', 'right'}:
            raise ValueError('Each optimized exposure requires both stereo cameras')
        left, right = pair['left'], pair['right']
        if (left['file_path'] in train) != (right['file_path'] in train):
            raise ValueError('A stereo pair crosses the train/heldout boundary')
        if (left['file_path'] in val) != (right['file_path'] in val):
            raise ValueError('A stereo pair crosses the validation boundary')
        a, b = np.asarray(left['transform_matrix']), np.asarray(right['transform_matrix'])
        relative = np.linalg.inv(a) @ b
        expected = np.eye(4)
        expected[0, 3] = selection['baseline_m']
        if not np.allclose(relative, expected, atol=2e-6):
            raise ValueError('Input stereo extrinsics do not match calibrated baseline')
        origins.append(a[:3, 3].tolist())
        if left['file_path'] not in train:
            heldout.append(i)
        for frame in pair.values():
            camera_pairs[str((dataset/frame['file_path']).absolute())] = i
    # The pinned Nerfstudio parser orders the frame records by filename.
    # verify_camera_pairing checks its actual result before any training.
    train_paths = sorted(str((dataset/name).absolute()) for name in train)
    return dict(stamps=stamps, pairs=pairs, origins=origins, heldout=heldout,
                camera_pairs=camera_pairs, train_paths=train_paths,
                train_pair_ids=[camera_pairs[path] for path in train_paths])


def verify_camera_pairing(manager, pairing):
    actual = [str(path.absolute()) for path in manager.train_dataparser_outputs.image_filenames]
    if actual != pairing['train_paths']:
        raise ValueError('Parsed camera ordering differs from configured stereo-pair ordering')
    eval_paths = [str(path.absolute()) for path in manager.eval_dataset._dataparser_outputs.image_filenames]
    heldout = set(pairing['heldout'])
    if any(pairing['camera_pairs'][path] not in heldout for path in eval_paths):
        raise ValueError('A training stereo pair appears in validation')


def skew(v):
    x, y, z = v.unbind(-1)
    zero = torch.zeros_like(x)
    return torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), -1).reshape(*v.shape[:-1], 3, 3)


class StereoRigCorrection(torch.nn.Module):
    def __init__(self, origins, train_pair_ids, heldout, translation_bound=.03, rotation_bound_degrees=1.):
        super().__init__()
        if not 0 < translation_bound <= .1 or not 0 < rotation_bound_degrees <= 5:
            raise ValueError('Pilot rig correction limits must be positive and at most 10 cm / 5 degrees')
        origins = torch.as_tensor(origins, dtype=torch.float32)
        if origins.ndim != 2 or origins.shape[1] != 3 or not torch.isfinite(origins).all():
            raise ValueError('Invalid stereo rig origins')
        self.translation_bound = float(translation_bound)
        self.rotation_bound = float(np.deg2rad(rotation_bound_degrees))
        self.delta = torch.nn.Parameter(torch.zeros(len(origins), 6))
        self.register_buffer('origins', origins)
        self.register_buffer('train_pair_ids', torch.tensor(train_pair_ids, dtype=torch.long))
        mask = torch.ones(len(origins), 1)
        mask[0] = 0
        mask[list(heldout)] = 0
        self.register_buffer('trainable', mask)

    def transform(self, pair_id):
        delta = self.delta[pair_id] * self.trainable[pair_id]
        rotation = torch.matrix_exp(skew(delta[..., 3:]))
        origin = self.origins[pair_id]
        translation = origin+delta[..., :3]-(rotation @ origin[..., None]).squeeze(-1)
        return torch.cat((rotation, translation[..., None]), -1)

    def apply(self, camera_to_worlds, camera_index):
        transform = self.transform(self.train_pair_ids[int(camera_index)])
        rotation, translation = transform[..., :3], transform[..., 3]
        return torch.cat((rotation @ camera_to_worlds[..., :3],
            (rotation @ camera_to_worlds[..., 3, None]+translation[..., None])), -1)

    def priors(self):
        delta = self.delta * self.trainable
        count = self.trainable.sum().clamp_min(1)
        return ((delta[:, :3]/self.translation_bound).square().sum()/count,
                (delta[:, 3:]/self.rotation_bound).square().sum()/count)

    @torch.no_grad()
    def project_(self, optimizer=None):
        before = self.delta.clone()
        for offset, limit in ((0, self.translation_bound), (3, self.rotation_bound)):
            part = self.delta[:, offset:offset+3]
            part *= (limit/part.norm(dim=-1, keepdim=True).clamp_min(limit)).clamp_max(1.)
        self.delta *= self.trainable
        changed = self.delta != before
        if optimizer is not None:
            for value in optimizer.state.get(self.delta, {}).values():
                if isinstance(value, torch.Tensor) and value.shape == changed.shape:
                    value.masked_fill_(changed, 0.)

    @torch.no_grad()
    def report(self):
        delta = self.delta * self.trainable
        t = float(delta[:, :3].norm(dim=-1).max())
        r = float(delta[:, 3:].norm(dim=-1).max())
        return dict(max_left_camera_translation_m=t, max_rotation_degrees=float(np.rad2deg(r)),
                    translation_bound_m=self.translation_bound,
                    rotation_bound_degrees=float(np.rad2deg(self.rotation_bound)),
                    first_pair_fixed=bool((self.delta[0] == 0).all()),
                    heldout_pairs_fixed=bool((self.delta[self.trainable[:, 0] == 0] == 0).all()),
                    finite=bool(torch.isfinite(self.delta).all()),
                    bounds_passed=t <= self.translation_bound*(1+1e-5) and r <= self.rotation_bound*(1+1e-5))


def export_trajectory(model, pairing, output):
    from scipy.spatial.transform import Rotation
    from geometry import CV_FROM_GL
    output = Path(output)
    rows, baseline_errors = [], []
    with torch.no_grad():
        correction = model.stereo_rig.transform(torch.arange(len(pairing['stamps']), device=model.device)).cpu().numpy()
    for i, stamp in enumerate(pairing['stamps']):
        delta = np.eye(4)
        delta[:3] = correction[i]
        pair = pairing['pairs'][stamp]
        original = [np.asarray(pair[side]['transform_matrix']) for side in ('left', 'right')]
        corrected = [delta @ pose for pose in original]
        baseline_errors.append(float(np.max(np.abs(np.linalg.inv(corrected[0]) @ corrected[1]
                                                    - np.linalg.inv(original[0]) @ original[1]))))
        cv = corrected[0] @ CV_FROM_GL
        q = Rotation.from_matrix(cv[:3, :3]).as_quat()
        rows.append(f'{stamp//1_000_000_000}.{stamp%1_000_000_000:09d} '+
                    ' '.join(f'{value:.12g}' for value in [*cv[:3, 3], *q])+'\n')
    (output/'OptimizedKeyFrameTrajectory.txt').write_text(''.join(rows))
    np.save(output/'StereoRigCorrections.npy', model.stereo_rig.delta.detach().cpu().numpy())
    report = model.stereo_rig.report()
    report.update(stereo_pairs=len(rows), max_stereo_extrinsic_matrix_difference=max(baseline_errors),
                  shared_left_world_se3=True, pivot='original left camera center',
                  independent_camera_optimization=False, heldout_rgb_used_for_pose_fitting=False)
    if (not all(report[key] for key in ('bounds_passed', 'finite', 'first_pair_fixed', 'heldout_pairs_fixed'))
            or report['max_stereo_extrinsic_matrix_difference'] > 2e-6):
        raise ValueError('Stereo rig correction validation failed')
    return report
