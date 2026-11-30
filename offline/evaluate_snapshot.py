#!/usr/bin/env python3
"""Copy and evaluate a completed Gaussian run without changing its source files.

Use run_limited.py around this command to measure and cap total process resources.
This command also caps PyTorch GPU allocations below --gpu-budget-mib. The source
must have successful training and resource reports; intermediate checkpoints use
a separate, explicitly labelled diagnostic workflow.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def copy_verified(source, target):
    source, target = Path(source).resolve(), Path(target)
    before = sha256(source)
    shutil.copy2(source, target)
    copied = sha256(target)
    if copied != before or sha256(source) != before:
        raise ValueError('Source changed while copying snapshot: '+str(source))
    return before


def prepare_snapshot(source, destination, resources):
    """Copy only a successful immutable run; retain its original status verbatim."""
    source, destination, resources = Path(source).resolve(), Path(destination).resolve(), Path(resources).resolve()
    if destination == source or source in destination.parents:
        raise ValueError('Snapshot output must be outside the source training directory')
    status = json.loads((source/'RunStatus.json').read_text())
    report = json.loads(resources.read_text())
    verification = json.loads((source/'FrameVerification.json').read_text())
    if (report.get('exit_code') != 0 or report.get('budget_exceeded') is not None
            or status.get('gaussian_trained') is not True
            or verification.get('post_training_checked') is not True):
        raise ValueError('Require successfully completed training and post-training frame checks')
    if status.get('mapper') != 'DN-Splatter':
        raise ValueError('This evaluator currently supports completed DN-Splatter runs')
    if not any(Path(arg).resolve() == source for arg in report.get('command', [])):
        raise ValueError('Resource report command does not identify the source training directory')
    config = Path(status['config_path']).resolve()
    checkpoints = sorted((config.parent/'nerfstudio_models').glob('step-*.ckpt'))
    if not checkpoints:
        raise ValueError('Completed source is missing its final checkpoint')
    checkpoint = checkpoints[-1]
    if (source/'ConstraintCheck.json').exists():
        if json.loads((source/'ConstraintCheck.json').read_text()).get('passed') is not True:
            raise ValueError('Source training failed its Gaussian constraints')
    required = ['FrameVerification.json', 'InputKeyFrameTrajectory.txt', 'DatasetReview.json']
    optional = ['ConstraintCheck.json', 'Selection.json', 'ORB_InputManifest.json',
                'StereoPriorManifest.json', 'TrainingManifest.json', 'DepthSupervision.json',
                'ResumeVerification.json', 'RigWarmstartVerification.json']
    if status.get('profile') == 'constrained':
        required.append('TrainingSettings.json')
    elif (source/'TrainingSettings.json').is_file():
        optional.append('TrainingSettings.json')
    if status.get('pose_optimization'):
        required.append('StereoRigPoseCheck.json')
        if not Path(status['dense_trajectory']).is_file():
            raise ValueError('Optimized source is missing its exported dense trajectory')
    for name in required:
        if not (source/name).is_file():
            raise ValueError('Source is missing '+name)
    destination.mkdir(parents=True, exist_ok=False)
    model = destination/'model'
    (model/'nerfstudio_models').mkdir(parents=True)
    checkpoint_copy = model/'nerfstudio_models'/checkpoint.name
    checkpoint_sha = copy_verified(checkpoint, checkpoint_copy)
    config_sha = copy_verified(config, model/config.name)
    files = {}
    for name in required+[name for name in optional if (source/name).is_file()]:
        files[name] = copy_verified(source/name, destination/name)
    files['SourceRunStatus.json'] = copy_verified(source/'RunStatus.json', destination/'SourceRunStatus.json')
    files['TrainingResources.json'] = copy_verified(resources, destination/'TrainingResources.json')
    if status.get('pose_optimization'):
        trajectory = Path(status['dense_trajectory']).resolve()
        files['OptimizedKeyFrameTrajectory.txt'] = copy_verified(trajectory, destination/'OptimizedKeyFrameTrajectory.txt')
        status['dense_trajectory'] = str(destination/'OptimizedKeyFrameTrajectory.txt')
    status['config_path'] = str(model/config.name)
    if (destination/'ConstraintCheck.json').exists():
        status['constraint_report'] = str(destination/'ConstraintCheck.json')
    status.update(snapshot_source_run=str(source), training_performed_here=False)
    save_json(destination/'RunStatus.json', status)
    provenance = dict(snapshot_only=True, training_performed_here=False,
        source_run=str(source), source_checkpoint=str(checkpoint),
        source_checkpoint_sha256=checkpoint_sha, copied_checkpoint_sha256=sha256(checkpoint_copy),
        source_config=str(config), source_config_sha256=config_sha,
        source_resources=str(resources), copied_metadata_sha256=files)
    save_json(destination/'SnapshotProvenance.json', provenance)
    return status, report, verification, checkpoint_copy, provenance


def select_frames(meta, count, previous_review=None):
    """Use either an evenly spaced held-out sample or an exact previous view list."""
    import numpy as np
    if count < 1:
        raise ValueError('Require at least one evaluation view')
    val = set(meta['val_filenames'])
    frames = [frame for frame in meta['frames'] if frame['file_path'] in val]
    if previous_review is not None:
        names = [view['view'] for view in previous_review['model']['views']]
        if not names or len(names) != len(set(names)) or not set(names) <= val:
            raise ValueError('Previous evaluation must contain unique, currently held-out views')
        lookup = {frame['file_path']: frame for frame in frames}
        return [lookup[name] for name in names]
    if not frames:
        raise ValueError('Dataset has no held-out views')
    indices = np.unique(np.linspace(0, len(frames)-1, min(count, len(frames))).round().astype(int))
    return [frames[index] for index in indices]


def free_view_diagnostics(ply, dataset, frames, destination):
    """Render identical recorded cameras and small sideways offsets, with alpha checks."""
    import cv2
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    import torch
    from gsplat import rasterization
    from geometry import CV_FROM_GL
    from review_offline import load_gaussians
    meta = json.loads((dataset/'transforms.json').read_text())
    model = load_gaussians(ply)
    K = torch.tensor([[meta['fl_x'], 0, meta['cx']], [0, meta['fl_y'], meta['cy']], [0, 0, 1]],
                     dtype=torch.float32, device='cuda')[None]
    degree = int(round(np.sqrt(model['colors'].shape[1])))-1
    fig, axes = plt.subplots(len(frames), 4, figsize=(18, 3.9*len(frames)), squeeze=False)
    cameras, diagnostics = [], []
    with torch.inference_mode():
        for row, frame in enumerate(frames):
            reference = cv2.cvtColor(cv2.imread(str(dataset/frame['file_path'])), cv2.COLOR_BGR2RGB)/255.
            axes[row, 0].imshow(reference)
            axes[row, 0].set_title('Recorded RGB '+Path(frame['file_path']).stem)
            for column, offset in enumerate((0., -.25, .25), 1):
                Twc = np.asarray(frame['transform_matrix']) @ CV_FROM_GL
                Twc[:3, 3] += offset*Twc[:3, 0]
                render, alpha, _ = rasterization(**model,
                    viewmats=torch.tensor(np.linalg.inv(Twc), dtype=torch.float32, device='cuda')[None],
                    Ks=K, width=meta['w'], height=meta['h'], packed=True, sh_degree=degree,
                    render_mode='RGB', rasterize_mode='classic', near_plane=.01, far_plane=1e10)
                rgb = np.clip(render[0].cpu().numpy(), 0, 1)
                if offset == 0:
                    dark = (rgb.mean(-1) < .07) & (reference.mean(-1) > .2)
                    opacity = alpha[0, ..., 0].cpu().numpy()
                    diagnostics.append(dict(view=frame['file_path'], unexpected_dark_fraction=float(dark.mean()),
                        dark_pixels=int(dark.sum()), mean_alpha=float(opacity.mean()),
                        dark_low_alpha_fraction=float((opacity[dark] < .25).mean()) if dark.any() else None,
                        dark_opaque_fraction=float((opacity[dark] > .9).mean()) if dark.any() else None))
                axes[row, column].imshow(rgb)
                axes[row, column].set_title('Rendered recorded pose' if not offset else f'Camera shifted {offset:+.2f} m sideways')
                cameras.append(dict(source=frame['file_path'], local_x_shift_m=offset, Twc_opencv=Twc.tolist()))
            for axis in axes[row]:
                axis.axis('off')
    fig.suptitle('Synthetic side views expose geometry; no measured RGB exists for shifted cameras')
    fig.tight_layout(); fig.savefig(destination/'free_view_comparison.png', dpi=130); plt.close(fig)
    save_json(destination/'FreeViewCameras.json', cameras)
    save_json(destination/'DarkPixelDiagnostics.json', diagnostics)
    del model
    torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('destination', type=Path, help='New directory outside the source run')
    parser.add_argument('--resources', type=Path, required=True)
    parser.add_argument('--compare-ply', type=Path)
    parser.add_argument('--views', type=int, default=144)
    parser.add_argument('--views-from-review', type=Path, help='Use the exact ordered withheld view list from this review')
    parser.add_argument('--free-views', action='store_true')
    parser.add_argument('--free-view-frame', action='append', default=[], help='Explicit held-out image path; repeat for consistent comparisons')
    parser.add_argument('--gpu-budget-mib', type=int, default=3072)
    args = parser.parse_args()
    if args.gpu_budget_mib < 1024:
        parser.error('GPU budget must allow at least 1024 MiB including CUDA context')
    status, resources, verification, checkpoint, provenance = prepare_snapshot(
        args.source, args.destination, args.resources)
    destination = args.destination.resolve()
    dataset = Path(status['dataset'])
    # Match the training entry point: direct SSH launches may not have sourced
    # CUDA's PATH, which makes gsplat silently disable its CUDA extension.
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
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction((args.gpu_budget_mib-400)*1024**2/
                                               torch.cuda.get_device_properties(0).total_memory)
    from review_offline import export_checkpoint, evaluate, comparison_figure, verify_review_cameras
    camera_review = verify_review_cameras(destination, dataset, status, verification)
    selection = json.loads((dataset/'selection.json').read_text())
    if (verification['atlas_sha256'] != sha256(Path(selection['native_run'])/'Map.osa')
            or verification['trajectory_sha256'] != sha256(destination/'InputKeyFrameTrajectory.txt')
            or verification.get('pose_frame_consistent') is not True):
        raise ValueError('Reference provenance or coordinate validation failed')
    previous = json.loads(args.views_from_review.read_text()) if args.views_from_review else None
    meta = json.loads((dataset/'transforms.json').read_text())
    frames = select_frames(meta, args.views, previous)
    ply = destination/'point_cloud.ply'
    count = export_checkpoint(checkpoint, ply)
    review = dict(snapshot_only=True, training_performed_here=False, snapshot_provenance=provenance,
        pose_frame_consistent=True, frame_verification=verification, resources=resources, gaussians=count,
        checkpoint=str(checkpoint), dataset=str(dataset), transforms_sha256=sha256(dataset/'transforms.json'),
        selection_sha256=sha256(dataset/'selection.json'),
        pose_optimization=bool(status.get('pose_optimization', False)), dense_camera_review=camera_review,
        heldout_pair_policy='Both stereo cameras excluded from training and seed fusion',
        depth_reference='Filtered FoundationStereo estimates, not surveyed ground truth',
        view_selection='Exact previous review list' if previous else 'Evenly spaced held-out frames',
        model=evaluate(ply, dataset, frames, destination/'previews', 'offline'))
    if (destination/'ConstraintCheck.json').exists():
        review['constraints'] = json.loads((destination/'ConstraintCheck.json').read_text())
    if args.compare_ply:
        review['comparison'] = evaluate(args.compare_ply.resolve(), dataset, frames, destination/'previews', 'previous')
        review['comparison_policy'] = 'Identical poses, images, rasterizer and black background; previous mapper may have trained on these views'
        comparison_figure(destination, review)
    save_json(destination/'Review.json', review)
    if args.free_views or args.free_view_frame:
        if args.free_view_frame:
            lookup = {frame['file_path']: frame for frame in meta['frames']}
            if not set(args.free_view_frame) <= set(meta['val_filenames']):
                raise ValueError('Free-view source frames must be held-out images')
            free_frames = [lookup[name] for name in args.free_view_frame]
        else:
            free_frames = [frames[i] for i in sorted(set((0, len(frames)//2, len(frames)-1)))]
        free_view_diagnostics(ply, dataset, free_frames, destination)
    print(json.dumps(dict(output=str(destination), gaussians=count, heldout_views=len(frames),
        model={k: v for k, v in review['model'].items() if k != 'views'},
        comparison={k: v for k, v in review.get('comparison', {}).items() if k != 'views'}), indent=2))


if __name__ == '__main__':
    main()
