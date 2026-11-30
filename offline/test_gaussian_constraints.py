"""Numerical tests; runnable on CPU with the pinned trainer's Torch install."""
import unittest

import torch

from gaussian_constraints import bounded_log_scales, project_log_scales_, scale_penalties


class GaussianConstraintTest(unittest.TestCase):
    def test_projection_enforces_metric_size_and_aspect_without_mutating_valid_axes(self):
        scales = torch.tensor([[.0001, .8, .03], [.01, .02, .03], [.04, .04, .04]])
        logs = scales.log().requires_grad_()
        projected = bounded_log_scales(logs, .002, .05, 4.)
        result = projected.exp()
        self.assertGreaterEqual(float(result.min()), .002*(1-1e-6))
        self.assertLessEqual(float(result.max()), .05*(1+1e-6))
        self.assertLessEqual(float((result.amax(-1)/result.amin(-1)).max()), 4.00001)
        torch.testing.assert_close(result[1:], scales[1:])
        projected.square().sum().backward()
        self.assertTrue(bool(torch.isfinite(logs.grad).all()))
        self.assertGreater(float(logs.grad[1:].abs().sum()), 0.)

    def test_projection_resets_only_affected_adam_moments(self):
        parameter = torch.nn.Parameter(torch.tensor([[.001, .3, .03], [.01, .02, .03]]).log())
        optimizer = torch.optim.Adam([parameter], lr=.001)
        parameter.square().sum().backward()
        optimizer.step()
        before = {name: value.clone() for name, value in optimizer.state[parameter].items()}
        changed = project_log_scales_(parameter, optimizer, .002, .05, 4.)
        self.assertTrue(bool(changed.any()))
        self.assertTrue(bool((~changed).any()))
        for name in ('exp_avg', 'exp_avg_sq'):
            state = optimizer.state[parameter][name]
            self.assertTrue(bool((state[changed] == 0).all()))
            torch.testing.assert_close(state[~changed], before[name][~changed])
        torch.testing.assert_close(optimizer.state[parameter]['step'], before['step'])

    def test_soft_terms_provide_finite_shape_gradients_inside_hard_limits(self):
        logs = torch.tensor([[.012, .02, .045], [.04, .04, .04]]).log().requires_grad_()
        aspect, size = scale_penalties(logs, .05, 4.)
        self.assertGreater(float(aspect), 0.)
        self.assertGreater(float(size), 0.)
        (aspect+size).backward()
        self.assertTrue(bool(torch.isfinite(logs.grad).all()))
        self.assertGreater(float(logs.grad.abs().sum()), 0.)


if __name__ == '__main__':
    unittest.main()
