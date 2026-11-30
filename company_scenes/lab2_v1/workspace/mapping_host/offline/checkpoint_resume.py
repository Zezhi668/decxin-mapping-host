"""Strict, non-destructive checkpoint continuation for the pinned NS trainer."""
from __future__ import annotations

import json
from pathlib import Path
import re

from prepare_dataset import sha256


def resolve_resume(checkpoint=None, directory=None):
    if checkpoint is None and directory is None:
        return None, None
    if checkpoint is not None and directory is not None:
        raise ValueError('Choose only one checkpoint resume source')
    if directory is not None:
        choices = list(Path(directory).resolve().rglob('step-*.ckpt'))
        choices = [p for p in choices if re.fullmatch(r'step-\d{9}\.ckpt', p.name)]
        if not choices:
            raise ValueError('No complete named checkpoints in resume directory')
        checkpoint = max(choices, key=lambda p: int(p.stem.split('-')[1]))
    checkpoint = Path(checkpoint).resolve(strict=True)
    source = next((p for p in checkpoint.parents if (p/'TrainingSettings.json').is_file()), None)
    if source is None:
        raise ValueError('Resume checkpoint must belong to a documented DECXIN training run')
    return checkpoint, source


def verify_resume_source(checkpoint, source, dataset, settings, warmstart_rig=False):
    """Check immutable identity and all effective model settings before GPU setup."""
    previous = json.loads((source/'TrainingSettings.json').read_text())
    for saved, current in (('Selection.json', 'selection.json'),
                           ('DatasetReview.json', 'DatasetReview.json'),
                           ('InputKeyFrameTrajectory.txt', 'InputKeyFrameTrajectory.txt')):
        if sha256(source/saved) != sha256(dataset/current):
            raise ValueError(f'Resume dataset provenance differs: {saved}')
    if Path(previous['arguments']['dataset']).resolve() != dataset:
        raise ValueError('Resume must use the original dataset directory')
    # Older frozen-pose runs predate these disabled-by-default options.
    disabled_pose_defaults = {
        'optimize_stereo_rig': False, 'rig_translation_bound_m': .03,
        'rig_rotation_bound_degrees': 1., 'rig_translation_prior': .01,
        'rig_rotation_prior': .01, 'rig_pair_ids': (), 'rig_first_pair_index': 0,
        'late_cull_alpha_thresh': .02,
    }
    previous_model = previous['model'].copy()
    for key, default in disabled_pose_defaults.items():
        if key in settings['model'] and key not in previous_model:
            previous_model[key] = default
    current_model = settings['model'].copy()
    allowed_model_changes = {}
    if warmstart_rig:
        if previous_model.get('optimize_stereo_rig') or not current_model.get('optimize_stereo_rig'):
            raise ValueError('Rig warmstart requires frozen source and enabled target stereo refinement')
        for key in tuple(current_model):
            if key == 'optimize_stereo_rig' or key.startswith('rig_'):
                previous_model.pop(key, None)
                current_model.pop(key, None)
        key = 'late_cull_alpha_thresh'
        previous_alpha, current_alpha = previous_model.get(key), current_model.get(key)
        if previous_alpha != current_alpha:
            if (not previous_model.get('constrained') or not current_model.get('constrained')
                    or previous_alpha is None or current_alpha is None
                    or not 0 < current_alpha <= previous_alpha):
                raise ValueError('Rig warmstart permits only a lower positive late-cull alpha')
            allowed_model_changes[key] = {'from': previous_alpha, 'to': current_alpha}
            previous_model[key] = current_alpha
    if previous_model != current_model:
        differing = sorted(k for k in previous_model.keys() | current_model.keys()
                           if previous_model.get(k) != current_model.get(k))
        raise ValueError(f'Resume model settings differ: {differing}')
    if previous['arguments']['seed'] != settings['arguments']['seed']:
        raise ValueError('Resume random seed differs')
    if settings['model'].get('optimize_stereo_rig') and not warmstart_rig:
        if previous['arguments'].get('rig_learning_rate') != settings['arguments'].get('rig_learning_rate'):
            raise ValueError('Resume stereo-rig optimizer settings differ')
    saved_dataset = previous.get('dataset_sha256')
    if saved_dataset and saved_dataset != settings['dataset_sha256']:
        raise ValueError('Resume camera/split dataset hashes differ')
    frame = json.loads((source/'FrameVerification.json').read_text())
    selection = json.loads((dataset/'selection.json').read_text())
    if (frame.get('atlas_sha256') != selection['atlas_sha256']
            or not frame.get('pose_frame_consistent') or frame.get('world_scale') != 1.):
        raise ValueError('Resume source frame verification failed')
    step = int(checkpoint.stem.split('-')[1])
    if step+1 >= settings['arguments']['steps']:
        raise ValueError('--steps is the final total and must exceed the saved step + 1')
    return dict(source_run=str(source), checkpoint=str(checkpoint), checkpoint_sha256=sha256(checkpoint),
                checkpoint_step=step, next_step=step+1, final_total_steps=settings['arguments']['steps'],
                mode='frozen_to_bounded_stereo_rig' if warmstart_rig else 'strict_continuation',
                allowed_model_changes=allowed_model_changes,
                optimizer_policy='Restore all existing moments/schedules; initialize only new stereo_rig group' if warmstart_rig
                                 else 'Restore all moments/schedules',
                model_settings_verified=True, dataset_provenance_verified=True,
                source_transforms_hash_available=bool(saved_dataset),
                random_stream_policy='Existing checkpoints do not store RNG state; seeded continuation is not bitwise replay')


