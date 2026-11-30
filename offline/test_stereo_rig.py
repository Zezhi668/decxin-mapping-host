"""CPU geometry, gradient and held-out isolation checks for rig refinement."""
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from stereo_rig import StereoRigCorrection, pairing_metadata


class StereoRigTest(unittest.TestCase):
    def test_late_cull_override_is_temporary_and_only_after_splitting(self):
        from decxin_dn import DecxinDNModel
        from dn_splatter.dn_model import DNSplatterModel
        model = object.__new__(DecxinDNModel)
        torch.nn.Module.__init__(model)
        model.config = SimpleNamespace(constrained=True, stop_split_at=100, gaussian_target=1000,
                                       cull_alpha_thresh=.02, late_cull_alpha_thresh=.005)
        model.gauss_params = torch.nn.ParameterDict({'means': torch.nn.Parameter(torch.zeros(3, 3))})
        observed = []
        def inspect_threshold(instance, optimizer, step):
            observed.append(instance.config.cull_alpha_thresh)
        with patch.object(DNSplatterModel, 'refinement_after', inspect_threshold):
            model.refinement_after(None, 99)
            model.refinement_after(None, 100)
        self.assertEqual(observed, [.02, .005])
        self.assertEqual(model.config.cull_alpha_thresh, .02)
        with patch.object(DNSplatterModel, 'refinement_after', side_effect=RuntimeError('fixture')):
            with self.assertRaisesRegex(RuntimeError, 'fixture'):
                model.refinement_after(None, 101)
        self.assertEqual(model.config.cull_alpha_thresh, .02)
        self.assertIsNone(model._growth_remaining)

    def model(self):
        return StereoRigCorrection([[0, 0, 0], [20, -10, 3], [1, 2, 3]], [0, 0, 1, 1], [2])

    def test_shared_transform_preserves_baseline_at_far_world_origin(self):
        model = self.model()
        left = torch.eye(4)
        left[:3, 3] = model.origins[1]
        right = left.clone()
        right[0, 3] += .065784
        with torch.no_grad():
            model.delta[1] = torch.tensor([.01, -.02, .01, .002, -.005, .008])
        a, b = left.clone(), right.clone()
        a[:3] = model.apply(left[None, :3], 2)[0]
        b[:3] = model.apply(right[None, :3], 3)[0]
        torch.testing.assert_close(torch.linalg.inv(a) @ b, torch.linalg.inv(left) @ right, atol=3e-6, rtol=1e-5)
        torch.testing.assert_close(a[:3, 3]-left[:3, 3], model.delta[1, :3], atol=2e-6, rtol=1e-5)
        self.assertLess(float((a[:3, 3]-left[:3, 3]).norm()), .03)

    def test_zero_initialized_rotation_has_finite_nonzero_pose_gradients(self):
        model = self.model()
        camera = torch.eye(4)[None, :3]
        camera[0, :, 3] = model.origins[1]
        corrected = model.apply(camera, 2)
        # Perspective reprojection depends on rotation and camera translation.
        point = torch.tensor([21., -9., 8.])
        local = (point-corrected[0, :, 3]) @ corrected[0, :, :3]
        loss = (local[:2]/local[2]-torch.tensor([.1, .15])).square().sum()
        loss.backward()
        self.assertTrue(bool(torch.isfinite(model.delta.grad).all()))
        self.assertGreater(float(model.delta.grad[1, :3].norm()), 0)
        self.assertGreater(float(model.delta.grad[1, 3:].norm()), 0)
        self.assertEqual(float(model.delta.grad[0].abs().sum()), 0)
        self.assertEqual(float(model.delta.grad[2].abs().sum()), 0)

    def test_projection_bounds_fix_first_and_heldout_and_reset_clipped_adam(self):
        model = self.model()
        optimizer = torch.optim.Adam(model.parameters(), lr=1.)
        model.delta.sum().backward()
        optimizer.step()
        model.project_(optimizer)
        report = model.report()
        self.assertTrue(report['bounds_passed'])
        self.assertTrue(report['first_pair_fixed'])
        self.assertTrue(report['heldout_pairs_fixed'])
        self.assertLessEqual(report['max_left_camera_translation_m'], .03000001)
        self.assertLessEqual(report['max_rotation_degrees'], 1.000001)
        self.assertEqual(float(optimizer.state[model.delta]['exp_avg'].abs().sum()), 0.)

    def test_cross_split_stereo_pair_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a, b = np.eye(4), np.eye(4)
            b[0, 3] = .06
            frames = [dict(timestamp_ns=1, stereo_side=side, file_path=side+'.png', transform_matrix=pose.tolist())
                      for side, pose in [('left', a), ('right', b)]]
            (root/'selection.json').write_text(json.dumps(dict(baseline_m=.06)))
            (root/'transforms.json').write_text(json.dumps(dict(frames=frames, train_filenames=['left.png'],
                                                               val_filenames=['right.png'])))
            with self.assertRaisesRegex(ValueError, 'train/heldout'):
                pairing_metadata(root)


if __name__ == '__main__':
    unittest.main()
