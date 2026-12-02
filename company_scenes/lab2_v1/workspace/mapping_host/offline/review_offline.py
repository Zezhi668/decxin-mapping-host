#!/usr/bin/env python3
"""Export standard 3DGS PLY and compare maps on identical withheld stereo views."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from geometry import CV_FROM_GL
from prepare_dataset import sha256, save_json


def export_checkpoint(checkpoint, output):
    import torch
    from plyfile import PlyData, PlyElement
    state = torch.load(checkpoint, map_location='cpu')['pipeline']

    def parameter(name):
        keys = [k for k in state if k.endswith('gauss_params.'+name)]
        if len(keys) != 1:
            raise ValueError('Expected one Gaussian parameter: '+name)
        value = state[keys[0]].detach().float().numpy()
        if not np.isfinite(value).all():
            raise ValueError('Nonfinite checkpoint parameter '+name)
        return value

    xyz, dc = parameter('means'), parameter('features_dc')
    rest = parameter('features_rest').transpose(0, 2, 1).reshape(len(xyz), -1)
    arrays = [xyz, np.zeros_like(xyz), dc, rest, parameter('opacities'),
              parameter('scales'), parameter('quats')]
    names = ['x', 'y', 'z', 'nx', 'ny', 'nz']
    names += ['f_dc_'+str(i) for i in range(3)]
    names += ['f_rest_'+str(i) for i in range(rest.shape[1])]
    names += ['opacity']+['scale_'+str(i) for i in range(3)]+['rot_'+str(i) for i in range(4)]
    packed = np.concatenate(arrays, axis=1).astype('<f4')
    vertices = np.empty(len(xyz), dtype=[(n, '<f4') for n in names])
    for i, name in enumerate(names):
        vertices[name] = packed[:, i]
    PlyData([PlyElement.describe(vertices, 'vertex')], text=False, byte_order='<').write(output)
    return len(xyz)


def load_gaussians(path):
    import torch
    from plyfile import PlyData
    v = PlyData.read(path)['vertex'].data

    def columns(names):
        values = np.stack([v[n] for n in names], axis=1).copy()
        if not np.isfinite(values).all():
            raise ValueError('Nonfinite PLY values')
        return torch.from_numpy(values).float().cuda()

    means = columns(['x', 'y', 'z'])
    dc = columns(['f_dc_'+str(i) for i in range(3)])[:, None]
    rest_names = sorted([n for n in v.dtype.names if n.startswith('f_rest_')], key=lambda n: int(n[7:]))
    if rest_names:
        if len(rest_names) % 3:
            raise ValueError('Invalid spherical harmonic coefficient count')
        rest = columns(rest_names).reshape(len(v), 3, -1).transpose(1, 2)
    else:
        # Official HI-SLAM2 uses SH degree zero: its PLY contains DC only.
        rest = torch.empty((len(v), 0, 3), dtype=dc.dtype, device=dc.device)
    coefficient_count = 1+len(rest_names)//3
    if int(round(np.sqrt(coefficient_count)))**2 != coefficient_count:
        raise ValueError('PLY spherical harmonic degree is not integral')
    return dict(means=means, quats=columns(['rot_'+str(i) for i in range(4)]),
                scales=columns(['scale_'+str(i) for i in range(3)]).exp(),
                opacities=columns(['opacity']).sigmoid()[:, 0], colors=torch.cat([dc, rest], 1))


def gaussian_shape_report(path, reference_scale=1.):
    """Inspect physical Gaussian shape independently of the training process."""
    from plyfile import PlyData
    vertices = PlyData.read(path)['vertex'].data
    if not np.isfinite(reference_scale) or reference_scale <= 0:
        raise ValueError('Gaussian metric scale must be positive and finite')
    scales = np.exp(np.stack([vertices['scale_'+str(i)] for i in range(3)], -1).astype(np.float64))/reference_scale
    ratio = scales.max(-1)/scales.min(-1)
    alpha = 1/(1+np.exp(-np.clip(vertices['opacity'].astype(np.float64), -80, 80)))
    if not np.isfinite(scales).all() or not np.isfinite(ratio).all():
        raise ValueError('Invalid Gaussian covariance in exported model')
    return dict(count=len(vertices), sigma_min_m=float(scales.min()), sigma_max_m=float(scales.max()),
        sigma_largest_axis_percentiles_m=dict(zip(('p50', 'p90', 'p95', 'p99'),
            np.percentile(scales.max(-1), [50, 90, 95, 99]).tolist())),
        aspect_max=float(ratio.max()), aspect_percentiles=dict(zip(('p50', 'p90', 'p95', 'p99'),
            np.percentile(ratio, [50, 90, 95, 99]).tolist())),
        fraction_sigma_above_5cm=float(np.mean(scales.max(-1) > .050001)),
        fraction_aspect_above_4=float(np.mean(ratio > 4.0001)),
        fraction_opacity_below_002=float(np.mean(alpha < .02)),
        scale_definition='Gaussian standard deviation; 3 sigma extends three times this distance')


def evaluate(ply, dataset, frames, destination, label, registration=None):
    import torch
    from gsplat import rasterization
    from skimage.metrics import structural_similarity
    model = load_gaussians(ply)
    meta = json.loads((dataset/'transforms.json').read_text())
    K = torch.tensor([[meta['fl_x'], 0, meta['cx']], [0, meta['fl_y'], meta['cy']], [0, 0, 1]],
                     dtype=torch.float32, device='cuda')[None]
    degree = int(round(np.sqrt(model['colors'].shape[1])))-1
    scores = []
    preview_indices = set(np.linspace(0, len(frames)-1, min(8, len(frames))).round().astype(int))
    destination.mkdir(parents=True, exist_ok=True)
    for previous_preview in destination.glob(label+'_*.png'):
        previous_preview.unlink()
    with torch.inference_mode():
        for i, frame in enumerate(frames):
            Twc_cv = np.asarray(frame['transform_matrix']) @ CV_FROM_GL
            scale = 1.
            if registration is not None:
                from dense_frame import camera_in_dense_frame
                Twc_cv = camera_in_dense_frame(Twc_cv, registration)
                scale = registration.scale
            view = torch.tensor(np.linalg.inv(Twc_cv), dtype=torch.float32, device='cuda')[None]
            render, alpha, _ = rasterization(**model, viewmats=view, Ks=K,
                  width=meta['w'], height=meta['h'], packed=True, sh_degree=degree,
                  render_mode='RGB+ED', rasterize_mode='classic', near_plane=.01*scale, far_plane=1e10*scale)
            result = render[0].cpu().numpy()
            result[..., 3] /= scale
            opacity = alpha[0, ..., 0].cpu().numpy()
            rgb = np.clip(result[..., :3], 0, 1)
            reference = cv2.cvtColor(cv2.imread(str(dataset/frame['file_path'])), cv2.COLOR_BGR2RGB)/255.
            depth = np.load(dataset/frame['depth_file_path'])
            valid = (depth > 0) & (opacity > .5) & np.isfinite(result[..., 3])
            difference = result[..., 3]-depth
            depth_support = np.isfinite(depth) & (depth > 0)
            item = {'view': frame['file_path'], 'psnr_db': float(-10*np.log10(max(1e-12, np.mean((rgb-reference)**2)))),
                    'ssim': float(structural_similarity(reference, rgb, data_range=1., channel_axis=-1)),
                    'reference_depth_pixels': int(np.sum(depth > 0)), 'compared_depth_pixels': int(valid.sum()),
                    'depth_mae_m': float(np.abs(difference[valid]).mean()) if valid.any() else None,
                    'front_of_stereo_fraction': float(np.mean(difference[valid] < -(.1+.05*depth[valid]))) if valid.any() else None,
                    'depth_coverage': float(valid.sum()/depth_support.sum()) if depth_support.any() else None,
                    'depth_p95_error_m': float(np.percentile(np.abs(difference[valid]), 95)) if valid.any() else None,
                    'depth_by_range': {}}
            for low, high in ((.25, 2.), (2., 4.), (4., 6.), (6., 10.)):
                in_range = valid & (depth >= low) & (depth < high)
                supported = depth_support & (depth >= low) & (depth < high)
                item['depth_by_range'][f'{low:g}-{high:g}m'] = dict(
                    pixels=int(in_range.sum()), reference_pixels=int(supported.sum()),
                    mae_m=float(np.abs(difference[in_range]).mean()) if in_range.any() else None,
                    coverage=float(in_range.sum()/supported.sum()) if supported.any() else None)
            scores.append(item)
            if i in preview_indices:
                # Magenta is geometry in front of the independent stereo surface;
                # cyan is behind it. Black means no valid depth comparison.
                error = np.zeros_like(rgb)
                magnitude = np.clip(np.abs(difference)/.5, 0, 1)*valid
                error[..., 0] = magnitude*(difference < 0)
                error[..., 1] = magnitude*(difference >= 0)
                error[..., 2] = magnitude
                panel = np.concatenate([reference, rgb, error], axis=1)
                cv2.imwrite(str(destination/(label+'_'+str(i).zfill(3)+'.png')),
                            cv2.cvtColor(np.uint8(np.clip(panel, 0, 1)*255), cv2.COLOR_RGB2BGR))
    del model
    torch.cuda.empty_cache()
    summary = {'gaussian_ply': str(ply), 'sha256': sha256(ply), 'views': scores,
               'shape': gaussian_shape_report(ply, registration.scale if registration is not None else 1.)}
    if registration is not None:
        summary['dense_from_reference'] = registration.as_dict()
        summary['shape']['coordinate_units'] = 'reference metres; PLY sigma divided by registration.scale'
        summary['depth_coordinate_units'] = 'reference metres'
    for key in ('psnr_db', 'ssim', 'depth_mae_m', 'front_of_stereo_fraction', 'depth_coverage', 'depth_p95_error_m'):
        values = [s[key] for s in scores if s[key] is not None]
        summary['mean_'+key] = float(np.mean(values)) if values else None
    return summary


def comparison_figure(run, review):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    views = review['model']['views']
    available = [i for i in range(len(views)) if (run/'previews'/f'offline_{i:03d}.png').exists()]
    selected = [available[j] for j in np.unique(np.linspace(0, len(available)-1, min(3, len(available))).round().astype(int))]
    fig, axes = plt.subplots(len(selected), 3, figsize=(15, 4.3*len(selected)), squeeze=False)
    for row, index in enumerate(selected):
        current = cv2.cvtColor(cv2.imread(str(run/'previews'/f'offline_{index:03d}.png')), cv2.COLOR_BGR2RGB)
        previous = cv2.cvtColor(cv2.imread(str(run/'previews'/f'previous_{index:03d}.png')), cv2.COLOR_BGR2RGB)
        width = current.shape[1]//3
        for column, im in enumerate((current[:, :width], current[:, width:2*width], previous[:, width:2*width])):
            axes[row, column].imshow(im)
            axes[row, column].axis('off')
        axes[row, 0].set_title('Recorded RGB: '+Path(views[index]['view']).stem)
        axes[row, 1].set_title(f'{review.get("model_label", "Offline stereo priors")}: {views[index]["psnr_db"]:.2f} dB')
        axes[row, 2].set_title(f'Previous map: {review["comparison"]["views"][index]["psnr_db"]:.2f} dB')
    fig.suptitle(review.get('figure_caption',
        'Identical frozen ORB camera poses and renderer; new training excludes these stereo pairs'))
    fig.tight_layout()
    fig.savefig(run/'heldout_comparison.png', dpi=140)
    plt.close(fig)


def verify_review_cameras(run, dataset, status, verification):
    """Bind optimized exports and independently ensure validation poses stayed fixed."""
    if not status.get('pose_optimization', False):
        return None
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from registration import load_tum
    path = Path(status['dense_trajectory'])
    if sha256(path) != verification.get('dense_trajectory_sha256'):
        raise ValueError('Optimized dense trajectory checksum mismatch')
    check = json.loads((run/'StereoRigPoseCheck.json').read_text())
    if (any(check.get(key) is not True for key in
            ('bounds_passed', 'finite', 'first_pair_fixed', 'heldout_pairs_fixed', 'shared_left_world_se3'))
            or check.get('heldout_rgb_used_for_pose_fitting') is not False
            or not 0 <= check['max_stereo_extrinsic_matrix_difference'] <= 2e-6):
        raise ValueError('Optimized camera report failed stereo or heldout checks')
    trajectory = load_tum(path)
    cameras = dict(zip(trajectory.stamp_ns.tolist(), trajectory.camera_to_world))
    meta = json.loads((dataset/'transforms.json').read_text())
    val = set(meta['val_filenames'])
    left = [f for f in meta['frames'] if f['stereo_side'] == 'left']
    if set(cameras) != {int(f['timestamp_ns']) for f in left}:
        raise ValueError('Optimized dense trajectory has different keyframe coverage')
    from scipy.spatial.transform import Rotation
    maximum_translation = maximum_rotation = 0.
    for frame in left:
        source = np.asarray(frame['transform_matrix']) @ CV_FROM_GL
        final = cameras[int(frame['timestamp_ns'])]
        maximum_translation = max(maximum_translation, float(np.linalg.norm(final[:3, 3]-source[:3, 3])))
        angle = np.degrees(np.linalg.norm(Rotation.from_matrix(source[:3, :3].T @ final[:3, :3]).as_rotvec()))
        maximum_rotation = max(maximum_rotation, float(angle))
        if frame['file_path'] in val or int(frame['timestamp_ns']) == min(cameras):
            if not np.allclose(source, final, atol=2e-6, rtol=0):
                raise ValueError('Heldout or first camera changed in optimized trajectory')
    if (maximum_translation > check['translation_bound_m']+2e-6
            or maximum_rotation > check['rotation_bound_degrees']+2e-4):
        raise ValueError('Exported camera corrections exceed their declared bounds')
    return dict(trajectory=str(path), sha256=sha256(path), heldout_cameras_unchanged=True,
                maximum_translation_m=maximum_translation, maximum_rotation_degrees=maximum_rotation,
                stereo_rig_report=check)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run', type=Path)
    p.add_argument('--resources', type=Path, required=True)
    p.add_argument('--compare-ply', type=Path)
    p.add_argument('--views', type=int, default=144)
    args = p.parse_args()
    run = args.run.resolve()
    status = json.loads((run/'RunStatus.json').read_text())
    verification = json.loads((run/'FrameVerification.json').read_text())
    resources = json.loads(args.resources.read_text())
    if resources['exit_code'] != 0 or resources['budget_exceeded'] or not status['gaussian_trained']:
        raise ValueError('Training did not complete within its resource budget')
    dataset = Path(status['dataset'])
    camera_review = verify_review_cameras(run, dataset, status, verification)
    selection = json.loads((dataset/'selection.json').read_text())
    if (verification['atlas_sha256'] != sha256(Path(selection['native_run'])/'Map.osa')
            or verification['trajectory_sha256'] != sha256(run/'InputKeyFrameTrajectory.txt')
            or not verification['pose_frame_consistent']):
        raise ValueError('Reference provenance or coordinate validation failed')
    if status.get('mapper') == 'gsplat-MCMC':
        from train_mcmc import export_checkpoint as export_mcmc_checkpoint
        checkpoints = [Path(status['checkpoint'])]
        exporter = export_mcmc_checkpoint
    else:
        checkpoints = sorted((Path(status['config_path']).parent/'nerfstudio_models').glob('step-*.ckpt'))
        exporter = export_checkpoint
    if not checkpoints:
        raise ValueError('Missing trained checkpoint')
    ply = run/'point_cloud.ply'
    count = exporter(checkpoints[-1], ply)
    meta = json.loads((dataset/'transforms.json').read_text())
    val = set(meta['val_filenames'])
    frames = [f for f in meta['frames'] if f['file_path'] in val]
    indices = np.unique(np.linspace(0, len(frames)-1, min(args.views, len(frames))).round().astype(int))
    frames = [frames[i] for i in indices]
    if not frames:
        raise ValueError('No withheld validation views')
    depth_status = dataset/'DepthStatus.json'
    depth_model = json.loads(depth_status.read_text()).get('model') if depth_status.is_file() else None
    depth_reference = f'Multiview-filtered {depth_model or "stereo"} depth estimates (metres)'
    review = {'pose_frame_consistent': True, 'frame_verification': verification,
              'resources': resources, 'gaussians': count, 'checkpoint': str(checkpoints[-1]),
              'heldout_pair_policy': 'Both stereo cameras excluded from training and seed fusion',
              'depth_reference': depth_reference,
              'pose_optimization': bool(status.get('pose_optimization', False)),
              'dense_camera_review': camera_review,
              'model': evaluate(ply, dataset, frames, run/'previews', 'offline')}
    if (run/'ConstraintCheck.json').exists():
        review['constraints'] = json.loads((run/'ConstraintCheck.json').read_text())
        if not review['constraints']['passed']:
            raise ValueError('Training failed Gaussian size/aspect constraints')
    if args.compare_ply:
        review['comparison'] = evaluate(args.compare_ply.resolve(), dataset, frames, run/'previews', 'previous')
        review['comparison_policy'] = 'Identical poses, images, rasterizer and black background; previous mapper may have trained on these views'
        comparison_figure(run, review)
    save_json(run/'Review.json', review)
    print(json.dumps({k: v for k, v in review.items() if k not in ('model', 'comparison')}, indent=2))
    print(json.dumps({name: {k: v for k, v in review[name].items() if k != 'views'}
                      for name in ('model', 'comparison') if name in review}, indent=2))


if __name__ == '__main__':
    main()
