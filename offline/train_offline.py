#!/usr/bin/env python3
"""Train DN-Splatter using immutable native ORB coordinates and poses."""
from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import asdict, fields
import json
import os
from pathlib import Path
import random
import shutil
import time

import numpy as np

from geometry import CV_FROM_GL
from prepare_dataset import sha256, save_json


def verify_parsed_cameras(manager, dataset):
    meta = json.loads((dataset/'transforms.json').read_text())
    # Keep exposure-specific symlink names: two exposures may contain identical
    # image bytes, while their camera poses are different.
    expected = {str((dataset/f['file_path']).absolute()): np.array(f['transform_matrix'])[:3] for f in meta['frames']}
    errors = []
    for parsed in (manager.train_dataparser_outputs, manager.eval_dataset._dataparser_outputs):
        np.testing.assert_allclose(parsed.dataparser_transform.cpu().numpy(), np.eye(4)[:3], atol=1e-7)
        if abs(parsed.dataparser_scale-1.) > 1e-8:
            raise ValueError('Trainer changed the metric scale')
        for path, pose in zip(parsed.image_filenames, parsed.cameras.camera_to_worlds):
            difference = float(np.max(np.abs(pose.cpu().numpy()-expected[str(path.absolute())])))
            errors.append(difference)
    if max(errors) > 2e-6:
        raise ValueError('Trainer camera poses differ from the frozen ORB reference')
    return max(errors)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('dataset', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--steps', type=int, default=30000)
    p.add_argument('--profile', choices=('balanced', 'quality', 'constrained'), default='balanced')
    p.add_argument('--gaussian-target', type=int)
    p.add_argument('--save-every', type=int, default=5000)
    p.add_argument('--eval-every', type=int, default=2000)
    p.add_argument('--depth-weight', type=float)
    p.add_argument('--normal-weight', type=float, default=.05)
    p.add_argument('--seed', type=int, default=73)
    p.add_argument('--min-sigma', type=float, default=.002)
    p.add_argument('--max-sigma', type=float, default=.05)
    p.add_argument('--max-aspect', type=float, default=4.)
    p.add_argument('--max-depth', type=float, default=6.)
    p.add_argument('--free-space-weight', type=float, default=.05)
    p.add_argument('--no-exposure-compensation', action='store_true')
    p.add_argument('--optimize-stereo-rig', action='store_true',
                   help='Pilot: shared bounded per-pair pose correction; first pair and heldout poses stay fixed')
    p.add_argument('--rig-translation-bound', type=float, default=.03)
    p.add_argument('--rig-rotation-bound-degrees', type=float, default=1.)
    p.add_argument('--rig-translation-prior', type=float, default=.01)
    p.add_argument('--rig-rotation-prior', type=float, default=.01)
    p.add_argument('--rig-learning-rate', type=float, default=.0001)
    p.add_argument('--late-cull-alpha', type=float, default=.02,
                   help='Constrained opacity cull threshold after densification ends; default preserves legacy behavior')
    resume = p.add_mutually_exclusive_group()
    resume.add_argument('--resume-checkpoint', type=Path)
    resume.add_argument('--resume-directory', type=Path)
    resume.add_argument('--warmstart-rig-checkpoint', type=Path,
                        help='Explicit frozen-to-rig pilot: restore Gaussian/exposure state, add only stereo-rig optimizer')
    args = p.parse_args()
    if args.gaussian_target is None:
        args.gaussian_target = {'quality': 3_000_000, 'constrained': 2_000_000, 'balanced': 1_000_000}[args.profile]
    if args.depth_weight is None:
        args.depth_weight = .3 if args.profile in ('quality', 'constrained') else .1
    from gaussian_constraints import validate_bounds
    validate_bounds(args.min_sigma, args.max_sigma, args.max_aspect)
    if args.gaussian_target < 1000 or args.depth_weight < 0 or args.normal_weight < 0 or args.max_depth <= .1:
        raise ValueError('Invalid training budget or loss/depth settings')
    dataset, output = args.dataset.resolve(), args.output.resolve()
    if output.exists() or args.steps < 1:
        raise ValueError('Require a new output directory and positive training budget')
    selection = json.loads((dataset/'selection.json').read_text())
    review = json.loads((dataset/'DatasetReview.json').read_text())
    native = Path(selection['native_run'])
    if (sha256(native/'Map.osa') != selection['atlas_sha256']
            or sha256(dataset/'InputKeyFrameTrajectory.txt') != selection['trajectory_sha256']
            or sha256(dataset/'selection.json') != review['selection_sha256']):
        raise ValueError('Dataset/reference provenance changed')
    os.environ.setdefault('TORCHINDUCTOR_COMPILE_THREADS', '2')
    # gsplat 1.0 checks nvcc via PATH as well as Torch's CUDA_HOME. Direct
    # Python/SSH launches must work without first sourcing run_pipeline.sh.
    cuda_home = Path(os.environ.get('CUDA_HOME', '/usr/local/cuda-11.8'))
    if (cuda_home/'bin/nvcc').is_file():
        os.environ.setdefault('CUDA_HOME', str(cuda_home))
        cuda_bin = str(cuda_home/'bin')
        if cuda_bin not in os.environ.get('PATH', '').split(os.pathsep):
            os.environ['PATH'] = cuda_bin+os.pathsep+os.environ.get('PATH', '')
    os.environ.setdefault('MAX_JOBS', '2')
    library = Path(__file__).resolve().parent/'lib'
    if library.is_dir():
        os.environ['LIBRARY_PATH'] = str(library)+':'+os.environ.get('LIBRARY_PATH', '')
    import torch
    from decxin_dn import decxin_dn
    from checkpoint_resume import resolve_resume, verify_resume_source
    from decxin_trainer import DecxinResumeTrainer, DecxinTrainerConfig
    if args.warmstart_rig_checkpoint and not args.optimize_stereo_rig:
        raise ValueError('--warmstart-rig-checkpoint requires --optimize-stereo-rig')
    checkpoint, resume_source = resolve_resume(args.resume_checkpoint or args.warmstart_rig_checkpoint,
                                              args.resume_directory)
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    output.mkdir(parents=True)
    shutil.copyfile(dataset/'InputKeyFrameTrajectory.txt', output/'InputKeyFrameTrajectory.txt')
    shutil.copyfile(native/'InputManifest.json', output/'ORB_InputManifest.json')
    shutil.copyfile(dataset/'selection.json', output/'Selection.json')
    shutil.copyfile(dataset/'DatasetReview.json', output/'DatasetReview.json')
    cfg = DecxinTrainerConfig(**{item.name: deepcopy(getattr(decxin_dn.config, item.name))
                                for item in fields(decxin_dn.config)})
    cfg._target = DecxinResumeTrainer
    cfg.warmstart_stereo_rig = bool(args.warmstart_rig_checkpoint)
    cfg.load_checkpoint = checkpoint
    cfg.output_dir = output
    cfg.experiment_name = 'model'
    cfg.timestamp = 'fixed'
    cfg.vis = 'tensorboard'
    cfg.max_num_iterations = args.steps
    cfg.steps_per_save = args.save_every
    cfg.steps_per_eval_image = args.eval_every
    cfg.steps_per_eval_batch = 100000000
    cfg.steps_per_eval_all_images = 100000000
    cfg.pipeline.datamanager.data = dataset
    cfg.pipeline.datamanager.dataparser.data = dataset
    cfg.pipeline.datamanager.dataparser.scene_scale = max(1., review['scene_scale'])
    if hasattr(cfg.pipeline.datamanager, 'cache_images_type'):
        cfg.pipeline.datamanager.cache_images_type = 'uint8'
    if hasattr(cfg.pipeline.datamanager, 'max_thread_workers'):
        cfg.pipeline.datamanager.max_thread_workers = 4
    cfg.pipeline.model.gaussian_target = args.gaussian_target
    if args.profile == 'quality':
        # Nerfstudio's splatfacto-big density/culling preset. Frozen world frame
        # and measured stereo priors are retained by the DECXIN adapter.
        cfg.pipeline.model.cull_alpha_thresh = .005
        cfg.pipeline.model.continue_cull_post_densification = False
        cfg.pipeline.model.densify_grad_thresh = .0006
    if args.profile == 'constrained':
        from nerfstudio.engine.optimizers import AdamOptimizerConfig
        model_cfg = cfg.pipeline.model
        model_cfg.constrained = True
        model_cfg.background_color = 'black'
        model_cfg.min_sigma_m, model_cfg.max_sigma_m = args.min_sigma, args.max_sigma
        model_cfg.max_aspect = args.max_aspect
        model_cfg.use_scale_regularization = True
        model_cfg.max_gauss_ratio = args.max_aspect
        model_cfg.surface_scale_weight = 0.  # No competing collapse of the shortest axis.
        model_cfg.cull_alpha_thresh = .02
        model_cfg.late_cull_alpha_thresh = args.late_cull_alpha
        model_cfg.continue_cull_post_densification = True
        model_cfg.cull_scale_thresh = args.max_sigma*1.01
        model_cfg.densify_grad_thresh = .0006
        model_cfg.max_supervised_depth_m = args.max_depth
        model_cfg.free_space_weight = args.free_space_weight
        model_cfg.exposure_compensation = not args.no_exposure_compensation
        if model_cfg.exposure_compensation:
            cfg.optimizers['exposure_affine'] = {
                'optimizer': AdamOptimizerConfig(lr=.001, eps=1e-15), 'scheduler': None}
    cfg.pipeline.model.measured_depth_weight = args.depth_weight
    cfg.pipeline.model.measured_normal_weight = args.normal_weight
    cfg.pipeline.model.stop_split_at = min(15000, max(1000, args.steps*2//3))
    if resume_source is not None:
        source_settings = json.loads((resume_source/'TrainingSettings.json').read_text())
        cfg.pipeline.model.stop_split_at = source_settings['model']['stop_split_at']
    # Keep enough time between opacity resets to see every training exposure
    # and still densify. Otherwise large stereo datasets can never split.
    if args.profile == 'constrained':
        nviews = len(json.loads((dataset/'transforms.json').read_text())['train_filenames'])
        cfg.pipeline.model.reset_alpha_every = max(cfg.pipeline.model.reset_alpha_every,
            (nviews+2*cfg.pipeline.model.refine_every)//cfg.pipeline.model.refine_every+1)
    pairing = None
    if args.optimize_stereo_rig:
        from nerfstudio.engine.optimizers import AdamOptimizerConfig
        from stereo_rig import pairing_metadata
        if (not 0 < args.rig_translation_bound <= .1 or not 0 < args.rig_rotation_bound_degrees <= 5.
                or args.rig_translation_prior <= 0 or args.rig_rotation_prior <= 0
                or not 0 < args.rig_learning_rate <= .001):
            raise ValueError('Invalid bounded stereo-rig pilot settings')
        pairing = pairing_metadata(dataset)
        cfg.pipeline.model.optimize_stereo_rig = True
        cfg.pipeline.model.rig_translation_bound_m = args.rig_translation_bound
        cfg.pipeline.model.rig_rotation_bound_degrees = args.rig_rotation_bound_degrees
        cfg.pipeline.model.rig_translation_prior = args.rig_translation_prior
        cfg.pipeline.model.rig_rotation_prior = args.rig_rotation_prior
        cfg.pipeline.model.rig_origins = tuple(tuple(origin) for origin in pairing['origins'])
        cfg.pipeline.model.rig_pair_ids = tuple(pairing['train_pair_ids'])
        cfg.pipeline.model.rig_heldout_pairs = tuple(pairing['heldout'])
        cfg.optimizers['stereo_rig'] = {'optimizer': AdamOptimizerConfig(lr=args.rig_learning_rate, eps=1e-15),
                                      'scheduler': None}
    settings = dict(arguments={key: str(value) if isinstance(value, Path) else value
                               for key, value in vars(args).items()} | {'dataset': str(dataset), 'output': str(output)},
        model={key: value for key, value in asdict(cfg.pipeline.model).items() if not key.startswith('_')
               and isinstance(value, (bool, int, float, str, type(None)))},
        exposure_policy='Training-only per-view RGB gain/bias; first exposure fixed; heldout and viewer use canonical colors',
        pose_policy=('Bounded shared world SE3 correction per stereo pair; first pair and heldout pairs fixed'
                     if args.optimize_stereo_rig else 'Frozen metric stereo rig; no independent left/right or gauge optimization'),
        source_sha256={name: sha256(Path(__file__).parent/name)
            for name in ('decxin_dn.py', 'gaussian_constraints.py', 'train_offline.py', 'checkpoint_resume.py', 'decxin_trainer.py', 'stereo_rig.py')},
        dataset_sha256={name: sha256(dataset/name) for name in
            ('selection.json', 'DatasetReview.json', 'InputKeyFrameTrajectory.txt', 'transforms.json')})
    if checkpoint is not None:
        resume_verification = verify_resume_source(checkpoint, resume_source, dataset, settings,
                                                  warmstart_rig=bool(args.warmstart_rig_checkpoint))
        save_json(output/('RigWarmstartVerification.json' if args.warmstart_rig_checkpoint else 'ResumeVerification.json'),
                  resume_verification)
    save_json(output/'TrainingSettings.json', settings)
    cfg.save_config()
    trainer = cfg.setup(local_rank=0, world_size=1)
    trainer.setup()
    if trainer.pipeline.model.camera_optimizer.config.mode != 'off':
        raise ValueError('Camera optimization must remain disabled')
    camera_error = verify_parsed_cameras(trainer.pipeline.datamanager, dataset)
    if pairing is not None:
        from stereo_rig import verify_camera_pairing
        verify_camera_pairing(trainer.pipeline.datamanager, pairing)
    if args.profile == 'constrained':
        coverage = []
        for batch in trainer.pipeline.datamanager.cached_train:
            depth = batch['sensor_depth']
            if isinstance(depth, torch.Tensor):
                depth = depth.detach().cpu().numpy()
            coverage.append(float(np.mean(np.isfinite(depth) & (depth > cfg.pipeline.model.depth_tolerance)
                                          & (depth <= args.max_depth))))
        save_json(output/'DepthSupervision.json', dict(training_views=len(coverage),
            zero_coverage_views=sum(value == 0 for value in coverage),
            coverage_quantiles={str(q): float(np.quantile(coverage, q)) for q in (0, .1, .25, .5, .75, .9, 1)},
            per_view_fraction=coverage, max_depth_m=args.max_depth,
            policy='Use only finite positive temporally validated stereo depth; zero-depth views retain RGB loss',
            loss='Mean over valid pixels of SmoothL1(log prediction, log target, beta=0.1) + SmoothL1(metric prediction, metric target, beta=0.1)',
            heldout_depth_used_for_training=False))
    frame_verification = {'pose_frame_consistent': True,
              'max_camera_matrix_difference': camera_error, 'world_scale': 1.,
              'dataparser_transform': np.eye(4)[:3].tolist(), 'atlas_sha256': selection['atlas_sha256'],
              'trajectory_sha256': selection['trajectory_sha256'], 'post_training_checked': False,
              'pose_optimization': bool(args.optimize_stereo_rig)}
    save_json(output/'FrameVerification.json', frame_verification)
    started = time.monotonic()
    trainer.train()
    final_error = verify_parsed_cameras(trainer.pipeline.datamanager, dataset)
    if sha256(native/'Map.osa') != selection['atlas_sha256']:
        raise ValueError('Reference atlas changed during Gaussian training')
    frame_verification['max_camera_matrix_difference'] = max(camera_error, final_error)
    frame_verification['post_training_checked'] = True
    if pairing is not None:
        from stereo_rig import export_trajectory
        rig_report = export_trajectory(trainer.pipeline.model, pairing, output)
        save_json(output/'StereoRigPoseCheck.json', rig_report)
        frame_verification.update(dense_trajectory_sha256=sha256(output/'OptimizedKeyFrameTrajectory.txt'),
            dense_pose_corrections_bounded=True, dense_reference_registration_required=True,
            stereo_rig_verification=rig_report)
    save_json(output/'FrameVerification.json', frame_verification)
    count = len(trainer.pipeline.model.means)
    if not torch.isfinite(trainer.pipeline.model.means).all():
        raise ValueError('Training produced nonfinite Gaussian positions')
    constraint_status = {}
    if args.profile == 'constrained':
        model = trainer.pipeline.model
        scales = model.scales.detach().exp()
        ratios = scales.amax(-1)/scales.amin(-1)
        finite = bool(torch.isfinite(scales).all())
        passed = (finite and float(scales.min()) >= args.min_sigma*(1-1e-5)
            and float(scales.max()) <= args.max_sigma*(1+1e-5)
            and float(ratios.max()) <= args.max_aspect*(1+1e-5) and count <= args.gaussian_target)
        report = dict(passed=passed, gaussians=count, min_sigma_m=float(scales.min()),
            max_sigma_m=float(scales.max()), max_aspect=float(ratios.max()),
            projected_gaussian_updates=model.constraint_projection_count,
            budget_limited_candidates=model.budget_limited_candidates,
            scales_finite=finite, camera_poses_fixed=not args.optimize_stereo_rig)
        if model.config.exposure_compensation:
            exposures = model.exposure_affine.detach().cpu().numpy()
            np.save(output/'ExposureParameters.npy', exposures)
            report.update(max_abs_exposure_log_gain=float(np.abs(exposures[:, :3]).max()),
                          max_abs_exposure_bias=float(np.abs(exposures[:, 3:]).max()))
        save_json(output/'ConstraintCheck.json', report)
        constraint_status = dict(constraints_passed=passed, sigma_min_m=report['min_sigma_m'],
            sigma_max_m=report['max_sigma_m'], gaussian_aspect_max=report['max_aspect'],
            exposure_compensation=model.config.exposure_compensation,
            constraint_report=str(output/'ConstraintCheck.json'))
        if not passed:
            raise ValueError('Final Gaussian constraints failed; reconstruction must not be packaged')
    save_json(output/'RunStatus.json', {'mapper': 'DN-Splatter', 'adapter': 'DECXIN masked metric stereo priors',
              'gaussian_trained': True, 'gaussian_iterations': args.steps,
              'input_keyframes': selection['selected_keyframes'], 'reference_keyframes': selection['reference_keyframes'],
              'gaussians': count, 'pose_source': 'final_ORB_SLAM3_stereo_imu_keyframes',
              'frame': selection['native_frame'], 'pose_optimization': bool(args.optimize_stereo_rig),
              'dense_trajectory': str(output/'OptimizedKeyFrameTrajectory.txt') if args.optimize_stereo_rig else None,
              'training_elapsed_s': time.monotonic()-started,
              'config_path': str(cfg.get_base_dir()/'config.yml'), 'dataset': str(dataset),
              'seed': args.seed, 'depth_weight': args.depth_weight, 'normal_weight': args.normal_weight,
              'profile': args.profile, 'gaussian_target': args.gaussian_target,
              'resumed_from': str(checkpoint) if checkpoint else None,
              'warmstarted_stereo_rig': bool(args.warmstart_rig_checkpoint),
              'cull_alpha_thresh': cfg.pipeline.model.cull_alpha_thresh,
              'late_cull_alpha_thresh': cfg.pipeline.model.late_cull_alpha_thresh,
              'continue_cull_post_densification': cfg.pipeline.model.continue_cull_post_densification,
              **constraint_status})


if __name__ == '__main__':
    main()
