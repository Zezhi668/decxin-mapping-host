"""Metric Gaussian constraints, independent of the rendering framework."""
import math

import torch


def validate_bounds(min_sigma, max_sigma, max_aspect):
    if not (0 < min_sigma <= max_sigma and max_aspect >= 1
            and all(math.isfinite(v) for v in (min_sigma, max_sigma, max_aspect))):
        raise ValueError('Require finite 0 < minimum sigma <= maximum sigma and aspect >= 1')


def bounded_log_scales(log_scales, min_sigma, max_sigma, max_aspect):
    """Shrink oversized axes; never inflate a thin axis to satisfy aspect ratio."""
    validate_bounds(min_sigma, max_sigma, max_aspect)
    bounded = log_scales.clamp(math.log(min_sigma), math.log(max_sigma))
    upper = bounded.amin(dim=-1, keepdim=True) + math.log(max_aspect)
    return torch.minimum(bounded, upper)


@torch.no_grad()
def project_log_scales_(parameter, optimizer, min_sigma, max_sigma, max_aspect):
    """Project in place and clear only Adam moments changed by projection."""
    projected = bounded_log_scales(parameter, min_sigma, max_sigma, max_aspect)
    changed = parameter != projected
    parameter.copy_(projected)
    if optimizer is not None:
        for value in optimizer.state.get(parameter, {}).values():
            if isinstance(value, torch.Tensor) and value.shape == parameter.shape:
                value.masked_fill_(changed, 0.)
    return changed


def scale_penalties(log_scales, max_sigma, max_aspect):
    """Smooth penalties act before the hard boundary, retaining useful gradients."""
    spread = log_scales.amax(-1) - log_scales.amin(-1)
    # A zero loss inside half the permitted log-aspect keeps surface anisotropy.
    aspect = torch.relu(spread - .5 * math.log(max_aspect)).square().mean()
    size = torch.relu(log_scales.exp() / max_sigma - .8).square().mean()
    return aspect, size
