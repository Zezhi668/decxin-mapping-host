"""DN-Splatter adapter: frozen poses and masked measured-depth supervision.

Upstream's normal-supervision=depth derives targets from rendered depth. Here
normal targets come from cached, validated stereo depth in OpenGL camera axes.
Invalid stereo pixels never supervise depth/normals. RGB still uses full views.
"""
from __future__ import annotations

from copy import copy, deepcopy
from dataclasses import dataclass, field
from typing import Type

import numpy as np
import random
import torch
import torch.nn.functional as F

from dn_splatter.dn_config import dn_splatter
from dn_splatter.dn_model import DNSplatterModel, DNSplatterModelConfig
from dn_splatter.dn_datamanager import DNSplatterDataManager, DNSplatterManagerConfig
from nerfstudio.models.splatfacto import SplatfactoModel
from nerfstudio.engine.callbacks import TrainingCallback, TrainingCallbackLocation

from gaussian_constraints import project_log_scales_, scale_penalties, validate_bounds


def measured_normals(depth, fx, fy, cx, cy):
    """Camera-facing GL normals and discontinuity/invalid masks from metric Z."""
    d = depth[..., 0]
    h, w = d.shape
    y, x = torch.meshgrid(torch.arange(h, device=d.device, dtype=d.dtype),
                          torch.arange(w, device=d.device, dtype=d.dtype), indexing='ij')
    p = torch.stack(((x-cx)*d/fx, (y-cy)*d/fy, d), dim=-1)
    du = p[1:-1, 2:]-p[1:-1, :-2]
    dv = p[2:, 1:-1]-p[:-2, 1:-1]
    n = F.normalize(torch.cross(dv, du, dim=-1), dim=-1, eps=1e-6)
    n = n * n.new_tensor([1., -1., -1.])
    neighbors = F.unfold(d[None, None], kernel_size=3).reshape(9, h-2, w-2)
    valid = (neighbors.min(0).values > 0) & (neighbors.max(0).values-neighbors.min(0).values < .03+.03*d[1:-1, 1:-1])
    return n, valid


@dataclass
class DecxinDNConfig(DNSplatterModelConfig):
    _target: Type = field(default_factory=lambda: DecxinDNModel)
    measured_depth_weight: float = .1
    measured_normal_weight: float = .05
    surface_scale_weight: float = .001
    gaussian_target: int = 1_000_000
    constrained: bool = False
    min_sigma_m: float = .002
    max_sigma_m: float = .05
    max_aspect: float = 4.
    anisotropy_weight: float = .01
    max_size_weight: float = .01
    free_space_weight: float = .05
    max_supervised_depth_m: float = 6.
    exposure_compensation: bool = False
    exposure_regularization: float = .01
    exposure_max_log_gain: float = .15
    exposure_max_bias: float = .04
    optimize_stereo_rig: bool = False
    rig_translation_bound_m: float = .03
    rig_rotation_bound_degrees: float = 1.
    rig_translation_prior: float = .01
    rig_rotation_prior: float = .01
    rig_origins: tuple = ()
    rig_pair_ids: tuple = ()
    rig_heldout_pairs: tuple = ()
    late_cull_alpha_thresh: float = .02


class DecxinDNModel(DNSplatterModel):
    config: DecxinDNConfig

    def populate_modules(self):
        super().populate_modules()
        if self.config.constrained:
            validate_bounds(self.config.min_sigma_m, self.config.max_sigma_m, self.config.max_aspect)
            if not 0 < self.config.late_cull_alpha_thresh <= self.config.cull_alpha_thresh:
                raise ValueError('Late culling alpha must be positive and no greater than the initial threshold')
            if self.num_points >= self.config.gaussian_target:
                raise ValueError('Constrained training needs Gaussian budget above the seed count for densification')
            project_log_scales_(self.scales, None, self.config.min_sigma_m,
                                self.config.max_sigma_m, self.config.max_aspect)
        if self.config.exposure_compensation:
            self.exposure_affine = torch.nn.Parameter(torch.zeros(self.num_train_data, 6))
        if self.config.optimize_stereo_rig:
            from stereo_rig import StereoRigCorrection
            if len(self.config.rig_pair_ids) != self.num_train_data:
                raise ValueError('Stereo pair metadata does not match the training cameras')
            if self.camera_optimizer.config.mode != 'off':
                raise ValueError('Independent camera optimization would violate the calibrated stereo rig')
            self.stereo_rig = StereoRigCorrection(self.config.rig_origins, self.config.rig_pair_ids,
                self.config.rig_heldout_pairs, self.config.rig_translation_bound_m,
                self.config.rig_rotation_bound_degrees)
        self.constraint_projection_count = 0
        self.budget_limited_candidates = 0
        self._growth_remaining = None

    def get_param_groups(self):
        groups = super().get_param_groups()
        if self.config.exposure_compensation:
            groups['exposure_affine'] = [self.exposure_affine]
        if self.config.optimize_stereo_rig:
            groups['stereo_rig'] = [self.stereo_rig.delta]
        return groups

    def get_outputs(self, camera):
        if self.config.optimize_stereo_rig and self.training:
            if not camera.metadata or 'cam_idx' not in camera.metadata:
                raise ValueError('Stereo pose refinement requires a known training camera index')
            # One corrected camera object drives projection, SH view directions,
            # normal axes and measured empty-space checks. A shallow object copy
            # retains the differentiable transform and leaves cached poses fixed.
            camera = copy(camera)
            camera.camera_to_worlds = self.stereo_rig.apply(camera.camera_to_worlds, camera.metadata['cam_idx'])
        outputs = super().get_outputs(camera)
        # Held-out views and the web viewer always render the canonical colors.
        # Never fit an exposure transform to a held-out target image.
        if self.config.exposure_compensation and self.training and outputs:
            idx = int(self.camera_idx)
            affine = self.exposure_affine[idx] if idx else self.exposure_affine[0] * 0
            outputs['rgb_canonical'] = outputs['rgb']
            outputs['rgb'] = (outputs['rgb'] * affine[:3].exp() + affine[3:]).clamp(0, 1)
        return outputs

    def get_training_callbacks(self, training_callback_attributes):
        callbacks = super().get_training_callbacks(training_callback_attributes)
        if self.config.constrained or self.config.exposure_compensation or self.config.optimize_stereo_rig:
            # Run after the optimizer AND upstream split/prune bookkeeping so
            # new child Gaussians are constrained before the next render/save.
            callbacks.append(TrainingCallback([TrainingCallbackLocation.AFTER_TRAIN_ITERATION],
                self.project_constraints, args=[training_callback_attributes.optimizers]))
        return callbacks

    @torch.no_grad()
    def project_constraints(self, optimizers, step):
        if self.config.optimize_stereo_rig:
            self.stereo_rig.project_(optimizers.optimizers['stereo_rig'])
        if self.config.constrained:
            changed = project_log_scales_(self.scales, optimizers.optimizers['scales'],
                self.config.min_sigma_m, self.config.max_sigma_m, self.config.max_aspect)
            self.constraint_projection_count += int(changed.any(-1).sum())
        if self.config.exposure_compensation:
            before = self.exposure_affine.clone()
            self.exposure_affine[:, :3].clamp_(-self.config.exposure_max_log_gain, self.config.exposure_max_log_gain)
            self.exposure_affine[:, 3:].clamp_(-self.config.exposure_max_bias, self.config.exposure_max_bias)
            self.exposure_affine[0] = 0  # Fix the radiometric gauge.
            changed = before != self.exposure_affine
            opt = optimizers.optimizers['exposure_affine']
            for value in opt.state.get(self.exposure_affine, {}).values():
                if isinstance(value, torch.Tensor) and value.shape == changed.shape:
                    value.masked_fill_(changed, 0.)

    def get_metrics_dict(self, outputs, batch):
        # Upstream DN metrics assume float image caching. Nerfstudio's base
        # handles uint8 caches without tripling the full dataset's RGB RAM.
        metrics = SplatfactoModel.get_metrics_dict(self, outputs, batch)
        truth = self.get_gt_img(batch['sensor_depth'])
        valid = (truth > 0) & torch.isfinite(truth)
        if self.config.constrained:
            valid &= truth <= self.config.max_supervised_depth_m
            scales = self.scales.detach().exp()
            metrics['sigma_max_m'] = scales.max()
            metrics['aspect_max'] = (scales.amax(-1)/scales.amin(-1)).max()
            metrics['stereo_valid_fraction'] = valid.float().mean()
        if valid.any():
            metrics['stereo_depth_mae_m'] = (outputs['depth'].detach()[valid]-truth[valid]).abs().mean()
        return metrics

    def get_image_metrics_and_images(self, outputs, batch):
        truth = self.get_gt_img(batch['image'])
        prediction = outputs['rgb']
        a, b = [im.permute(2, 0, 1)[None] for im in (truth, prediction)]
        return {'psnr': float(self.psnr(a, b)), 'ssim': float(self.ssim(a, b))}, {'img': torch.cat([truth, prediction], dim=1)}

    def get_loss_dict(self, outputs, batch, metrics_dict=None):
        loss = SplatfactoModel.get_loss_dict(self, outputs, batch, metrics_dict)
        truth = self.get_gt_img(batch['sensor_depth']).to(self.device)
        prediction = outputs['depth']
        valid = (truth > self.config.depth_tolerance) & torch.isfinite(truth)
        if self.config.constrained:
            valid &= truth <= self.config.max_supervised_depth_m
        # Keep a finite zero connected to the graph when a view has no valid depth.
        depth_loss = prediction.sum()*0
        normal_loss = depth_loss
        if valid.any():
            depth_loss = F.smooth_l1_loss(torch.log(prediction[valid].clamp_min(.01)),
                                          torch.log(truth[valid].clamp_min(.01)), beta=.1)
            if self.config.constrained:
                # Metric residual remains meaningful at range; the log term
                # alone makes large absolute depth errors cheap at distance.
                depth_loss += F.smooth_l1_loss(prediction[valid], truth[valid], beta=.1)
            normal_depth = torch.where(valid, truth, 0.) if self.config.constrained else truth
            n, keep = measured_normals(normal_depth, self.camera.fx.item(), self.camera.fy.item(),
                                        self.camera.cx.item(), self.camera.cy.item())
            if keep.any():
                rendered = (2*outputs['normal'][1:-1, 1:-1]-1)
                rendered = F.normalize(rendered, dim=-1, eps=1e-6)
                normal_loss = (1-(rendered[keep]*n[keep]).sum(-1).clamp(-1, 1)).mean()
        loss['measured_depth'] = depth_loss*self.config.measured_depth_weight
        loss['measured_normal'] = normal_loss*self.config.measured_normal_weight
        loss['surface_scale'] = self.scales.exp().min(dim=-1).values.mean()*self.config.surface_scale_weight
        if self.config.constrained:
            aspect, size = scale_penalties(self.scales, self.config.max_sigma_m, self.config.max_aspect)
            loss['anisotropy'] = aspect*self.config.anisotropy_weight
            loss['maximum_size'] = size*self.config.max_size_weight
            loss['measured_free_space'] = self.free_space_loss(truth)*self.config.free_space_weight
        if self.config.exposure_compensation:
            loss['exposure_prior'] = self.exposure_affine.square().mean()*self.config.exposure_regularization
        if self.config.optimize_stereo_rig:
            translation, rotation = self.stereo_rig.priors()
            loss['rig_translation_prior'] = translation*self.config.rig_translation_prior
            loss['rig_rotation_prior'] = rotation*self.config.rig_rotation_prior
        return loss

    def free_space_loss(self, depth):
        """Penalize opacity of visible Gaussians in measured empty space.

        Stereo uncertainty grows with depth, so retain a 5cm + 3% margin.
        This supplements expected-depth supervision, which can otherwise hide
        a front floater behind compensating farther Gaussians.
        """
        indices = self.vis_indices
        if len(indices) == 0:
            return self.opacities.sum()*0
        # Bound per-step work while using a new random subset every iteration.
        if len(indices) > 65536:
            indices = indices[torch.randperm(len(indices), device=indices.device)[:65536]]
        c2w = self.camera.camera_to_worlds.squeeze(0)
        xyz = (self.means[indices]-c2w[:3, 3]) @ c2w[:3, :3]
        xyz = xyz*xyz.new_tensor([1., -1., -1.])  # GL to CV camera axes
        z = xyz[:, 2]
        x = self.camera.fx.item()*xyz[:, 0]/z.clamp_min(.01)+self.camera.cx.item()
        y = self.camera.fy.item()*xyz[:, 1]/z.clamp_min(.01)+self.camera.cy.item()
        height, width = depth.shape[:2]
        grid = torch.stack((2*(x+.5)/width-1, 2*(y+.5)/height-1), -1)
        # Sampling locations are fixed for this test; positions receive depth
        # gradients along z, never gradients that escape laterally into holes.
        observed = F.grid_sample(depth.permute(2, 0, 1)[None], grid.detach()[None, None],
                                 mode='nearest', align_corners=False).reshape(-1)
        valid = ((observed > self.config.depth_tolerance) & (observed <= self.config.max_supervised_depth_m)
                 & (z > .1) & (x >= 1) & (x < width-1) & (y >= 1) & (y < height-1))
        if not valid.any():
            return self.opacities.sum()*0
        empty = torch.relu(observed[valid]-z[valid]-(.05+.03*observed[valid]))
        return (empty*self.opacities[indices[valid]].sigmoid().reshape(-1)).mean()

    def _limit_growth(self, mask, cost):
        if not self.config.constrained or self._growth_remaining is None:
            return
        indices = torch.where(mask)[0]
        allowed = max(0, self._growth_remaining//cost)
        if len(indices) > allowed:
            self.budget_limited_candidates += len(indices)-allowed
            # Split/duplicate the strongest visible contributors first.
            scores = self.opacities[indices].detach().sigmoid().reshape(-1)
            chosen = indices[torch.topk(scores, allowed).indices]
            mask.fill_(False)
            mask[chosen] = True
        self._growth_remaining -= int(mask.sum())*cost

    def split_gaussians(self, split_mask, samps):
        self._limit_growth(split_mask, max(1, samps-1))
        return super().split_gaussians(split_mask, samps)

    def dup_gaussians(self, dup_mask):
        self._limit_growth(dup_mask, 1)
        return super().dup_gaussians(dup_mask)

    def refinement_after(self, optimizers, step):
        # Stop adding new primitives near the budget, while preserving upstream
        # opacity/size culling. Resource monitoring also bounds actual process VRAM.
        original = self.config.stop_split_at
        original_alpha = self.config.cull_alpha_thresh
        if self.config.constrained and step >= original:
            self.config.cull_alpha_thresh = self.config.late_cull_alpha_thresh
        if self.config.constrained:
            self._growth_remaining = max(0, self.config.gaussian_target-self.num_points)
        elif self.num_points >= self.config.gaussian_target//2:
            self.config.stop_split_at = min(original, step)
        try:
            return super().refinement_after(optimizers, step)
        finally:
            self.config.stop_split_at = original
            self.config.cull_alpha_thresh = original_alpha
            self._growth_remaining = None


class DecxinDNManager(DNSplatterDataManager):
    def next_train(self, step):
        # Upstream walks frames in time order. Uniform shuffled epochs avoid
        # training only the same moving local region during densification.
        if len(self.train_unseen_cameras) == len(self.train_dataset):
            random.shuffle(self.train_unseen_cameras)
        return super().next_train(step)


@dataclass
class DecxinDNManagerConfig(DNSplatterManagerConfig):
    _target: Type = field(default_factory=lambda: DecxinDNManager)


decxin_dn = deepcopy(dn_splatter)
decxin_dn.description = 'DECXIN fixed-pose DN-Splatter with masked metric stereo depth and normals'
decxin_dn.config.method_name = 'decxin-dn'
decxin_dn.config.pipeline.model = DecxinDNConfig(
    use_depth_loss=True, depth_lambda=.1, normal_supervision='depth', two_d_gaussians=False,
    use_normal_tv_loss=False, num_downscales=0,
)
decxin_dn.config.pipeline.datamanager = DecxinDNManagerConfig(
    dataparser=deepcopy(dn_splatter.config.pipeline.datamanager.dataparser))
parser = decxin_dn.config.pipeline.datamanager.dataparser
parser.orientation_method = 'none'
parser.center_method = 'none'
parser.auto_scale_poses = False
parser.scale_factor = 1.
parser.depth_unit_scale_factor = 1.
parser.downscale_factor = 1
parser.load_normals = False
parser.load_pcd_normals = False
decxin_dn.config.pipeline.datamanager.cache_images = 'cpu'
