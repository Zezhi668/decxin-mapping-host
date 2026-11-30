"""CPU checks for optimizer rebinding and final-total resume semantics."""
from pathlib import Path
import json
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from nerfstudio.engine.optimizers import Optimizers
from nerfstudio.engine.trainer import Trainer
from decxin_trainer import DecxinResumeTrainer, checkpoint_optimizer_states
from checkpoint_resume import verify_resume_source
from prepare_dataset import sha256


class ResumeTest(unittest.TestCase):
    def test_empty_derived_normals_state_is_removed_without_discarding_moments(self):
        parameter = torch.nn.Parameter(torch.ones(2))
        optimizer = torch.optim.Adam([parameter])
        state = dict(normals=dict(state={0: {}}, param_groups=optimizer.state_dict()['param_groups']))
        cleaned = checkpoint_optimizer_states(state)
        optimizer.load_state_dict(cleaned['normals'])
        self.assertEqual(len(optimizer.state), 0)
        parameter.sum().backward()
        optimizer.step()
        actual = optimizer.state_dict()
        cleaned = checkpoint_optimizer_states(dict(normals=actual))
        self.assertIs(cleaned['normals']['state'][0]['exp_avg'], actual['state'][0]['exp_avg'])
        self.assertIs(cleaned['normals']['state'][0]['exp_avg_sq'], actual['state'][0]['exp_avg_sq'])
        del actual['state'][0]['step']
        with self.assertRaisesRegex(ValueError, 'Incomplete nonempty'):
            checkpoint_optimizer_states(dict(normals=actual))

    def test_warmstart_allows_only_rig_settings_and_same_dataset(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data, source = root/'dataset', root/'source'
            data.mkdir()
            source.mkdir()
            for saved, current, payload in (
                    ('Selection.json', 'selection.json', {'atlas_sha256': 'abc'}),
                    ('DatasetReview.json', 'DatasetReview.json', {'review': True}),
                    ('InputKeyFrameTrajectory.txt', 'InputKeyFrameTrajectory.txt', {'poses': 'same'})):
                (data/current).write_text(json.dumps(payload))
                (source/saved).write_bytes((data/current).read_bytes())
            (source/'FrameVerification.json').write_text(json.dumps(dict(atlas_sha256='abc',
                pose_frame_consistent=True, world_scale=1.)))
            old = dict(arguments=dict(dataset=str(data), steps=30, seed=73),
                       model=dict(constrained=True, measured_depth_weight=.3, optimize_stereo_rig=False))
            (source/'TrainingSettings.json').write_text(json.dumps(old))
            settings = json.loads(json.dumps(old))
            settings['model'].update(optimize_stereo_rig=True, rig_translation_bound_m=.03)
            settings['dataset_sha256'] = {}
            checkpoint = source/'step-000000012.ckpt'
            checkpoint.write_bytes(b'metadata fixture')
            with self.assertRaisesRegex(ValueError, 'model settings differ'):
                verify_resume_source(checkpoint, source, data, settings)
            report = verify_resume_source(checkpoint, source, data, settings, warmstart_rig=True)
            self.assertEqual(report['mode'], 'frozen_to_bounded_stereo_rig')
            settings['model']['measured_depth_weight'] = .01
            with self.assertRaisesRegex(ValueError, 'model settings differ'):
                verify_resume_source(checkpoint, source, data, settings, warmstart_rig=True)
            settings['model']['measured_depth_weight'] = .3
            settings['model']['late_cull_alpha_thresh'] = .005
            report = verify_resume_source(checkpoint, source, data, settings, warmstart_rig=True)
            self.assertEqual(report['allowed_model_changes']['late_cull_alpha_thresh'], {'from': .02, 'to': .005})
            with self.assertRaisesRegex(ValueError, 'model settings differ'):
                verify_resume_source(checkpoint, source, data, settings)
            settings['model']['late_cull_alpha_thresh'] = .03
            with self.assertRaisesRegex(ValueError, 'lower positive'):
                verify_resume_source(checkpoint, source, data, settings, warmstart_rig=True)
            settings['model']['late_cull_alpha_thresh'] = .005
            (data/'InputKeyFrameTrajectory.txt').write_text('changed poses')
            with self.assertRaisesRegex(ValueError, 'provenance differs'):
                verify_resume_source(checkpoint, source, data, settings, warmstart_rig=True)

    def test_checkpoint_rebinds_resized_parameters_and_restores_moments(self):
        with tempfile.TemporaryDirectory() as tmp:
            parameter = torch.nn.Parameter(torch.tensor([1., 2., 3.]))
            old_optimizer = torch.optim.Adam([parameter], lr=.01)
            parameter.sum().backward()
            old_optimizer.step()
            checkpoint = Path(tmp)/'step-000000012.ckpt'
            torch.save(dict(step=12, pipeline={'weights': parameter.detach()},
                optimizers={'weights': old_optimizer.state_dict()}, schedulers={}, scalers={}), checkpoint)
            state = {'parameter': torch.nn.Parameter(torch.zeros(2))}
            model = SimpleNamespace(update_to_step=lambda step: state.update(model_step=step))
            def load_pipeline(payload, step):
                state['parameter'] = torch.nn.Parameter(payload['weights'])
            pipeline = SimpleNamespace(load_pipeline=load_pipeline, model=model,
                get_param_groups=lambda: {'weights': [state['parameter']]})
            def optimizers():
                opt = torch.optim.Adam([state['parameter']], lr=.01)
                return SimpleNamespace(optimizers={'weights': opt},
                    load_optimizers=lambda saved: opt.load_state_dict(saved['weights']),
                    load_schedulers=lambda saved: self.assertEqual(saved, {}))
            trainer = object.__new__(DecxinResumeTrainer)
            trainer.config = SimpleNamespace(load_checkpoint=checkpoint, max_num_iterations=30)
            trainer.pipeline = pipeline
            trainer.optimizers = optimizers()  # Deliberately holds the soon-replaced parameter.
            trainer.setup_optimizers = optimizers
            trainer.grad_scaler = SimpleNamespace(load_state_dict=lambda state: self.assertEqual(state, {}))
            trainer._load_checkpoint()
            current = state['parameter']
            optimizer = trainer.optimizers.optimizers['weights']
            self.assertIs(optimizer.param_groups[0]['params'][0], current)
            self.assertEqual(current.shape, (3,))
            torch.testing.assert_close(optimizer.state[current]['exp_avg'], old_optimizer.state[parameter]['exp_avg'])
            self.assertEqual(trainer._start_step, 13)
            self.assertEqual(state['model_step'], 12)
            before = current.detach().clone()
            optimizer.zero_grad()
            current.sum().backward()
            optimizer.step()
            self.assertTrue(bool((current.detach() < before).all()))
            observed = {}
            def fake_train(instance):
                observed['last_step'] = instance._start_step+instance.config.max_num_iterations-1
            with patch.object(Trainer, 'train', fake_train):
                trainer.train()
            self.assertEqual(observed['last_step'], 29)
            self.assertEqual(trainer.config.max_num_iterations, 30)


if __name__ == '__main__':
    unittest.main()
