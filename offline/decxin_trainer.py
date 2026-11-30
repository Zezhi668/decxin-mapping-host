"""Checkpoint loading that preserves optimizer bindings and total step budget."""
from dataclasses import dataclass, field
from typing import Type
import torch
from nerfstudio.engine.trainer import Trainer, TrainerConfig


def checkpoint_optimizer_states(states):
    """Drop only never-stepped empty state entries written by DN refinement.

    The pinned Torch Adam loader expects ``step`` in every serialized entry,
    including empty entries created when DN touches its derived-normal group.
    Keeping that parameter absent from state lets Adam initialize it if it ever
    receives a gradient. Every nonempty moment tensor is retained verbatim.
    """
    cleaned = {}
    for name, optimizer in states.items():
        state = {}
        for index, entry in optimizer['state'].items():
            if not entry:
                print(f'Checkpoint {name}[{index}]: omit empty never-stepped Adam state')
                continue
            if not all(key in entry for key in ('step', 'exp_avg', 'exp_avg_sq')):
                raise ValueError(f'Incomplete nonempty Adam state in {name}[{index}]')
            state[index] = entry
        cleaned[name] = dict(optimizer, state=state)
    return cleaned


@dataclass
class DecxinTrainerConfig(TrainerConfig):
    _target: Type = field(default_factory=lambda: DecxinResumeTrainer)
    warmstart_stereo_rig: bool = False


class DecxinResumeTrainer(Trainer):
    def _load_checkpoint(self):
        if self.config.load_checkpoint is None:
            return super()._load_checkpoint()
        loaded = torch.load(self.config.load_checkpoint, map_location='cpu')
        for key in ('step', 'pipeline', 'optimizers', 'schedulers', 'scalers'):
            if key not in loaded:
                raise ValueError(f'Incomplete checkpoint: missing {key}')
        expected_step = int(self.config.load_checkpoint.stem.split('-')[1])
        if int(loaded['step']) != expected_step:
            raise ValueError('Checkpoint filename and payload steps differ')
        warmstart = getattr(self.config, 'warmstart_stereo_rig', False)
        if warmstart:
            existing = {key.removeprefix('module.') for key in loaded['pipeline']}
            expected_missing = {'_model.stereo_rig.'+name for name in
                                ('delta', 'origins', 'train_pair_ids', 'trainable')}
            if set(self.pipeline.state_dict())-existing != expected_missing:
                raise ValueError('Rig warmstart must add only the new stereo-rig parameters/buffers')
            if any(key.startswith('_model.stereo_rig.') for key in existing):
                raise ValueError('Rig warmstart requires a frozen-pose source checkpoint')
        self.pipeline.load_pipeline(loaded['pipeline'], loaded['step'])
        # Splatfacto.load_state_dict replaces Parameter objects to fit the
        # checkpoint's Gaussian count. The pinned NS loader leaves the
        # pre-load optimizers referencing those discarded Parameters.
        self.optimizers = self.setup_optimizers()
        expected_new = {'stereo_rig'} if warmstart else set()
        if set(self.optimizers.optimizers)-expected_new != set(loaded['optimizers']):
            raise ValueError('Checkpoint optimizer groups do not match model')
        self.optimizers.load_optimizers(checkpoint_optimizer_states(loaded['optimizers']))
        self.optimizers.load_schedulers(loaded['schedulers'])
        self.grad_scaler.load_state_dict(loaded['scalers'])
        self._start_step = int(loaded['step'])+1
        self.pipeline.model.update_to_step(loaded['step'])
        groups = self.pipeline.get_param_groups()
        for name, optimizer in self.optimizers.optimizers.items():
            actual = {id(p) for group in optimizer.param_groups for p in group['params']}
            if actual != {id(p) for p in groups[name]}:
                raise ValueError(f'Restored optimizer {name} is not bound to model parameters')
        print(f'Resumed checkpoint {self.config.load_checkpoint} at step {self._start_step}; optimizer bindings verified')

    def train(self):
        # Pinned NS treats max_num_iterations as extra iterations. Public
        # DECXIN --steps remains the final total for both fresh/resumed runs.
        final_total = self.config.max_num_iterations
        self.config.max_num_iterations = final_total-self._start_step
        if self.config.max_num_iterations <= 0:
            raise ValueError('Checkpoint already reached requested total steps')
        try:
            return super().train()
        finally:
            self.config.max_num_iterations = final_total

