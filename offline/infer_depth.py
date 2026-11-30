#!/usr/bin/env python3
"""Cache FoundationStereo disparities with checked left/right consistency."""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

import cv2
import numpy as np

from geometry import stereo_depth
from prepare_dataset import sha256, save_json


def same_exposure_export(selection, previous):
    """Accept a hash-bound gyro-only export correction for pose-independent depth.

    The new manifest must differ solely by a correction report bound to the
    prior export. Camera settings and image files are checked by the caller.
    """
    if selection['input_manifest_sha256'] == previous['input_manifest_sha256']:
        return True
    path = Path(selection['dataset'])/'export_manifest.json'
    old_path = Path(previous['dataset'])/'export_manifest.json'
    if (sha256(path) != selection['input_manifest_sha256']
            or sha256(old_path) != previous['input_manifest_sha256']):
        return False
    current, old = json.loads(path.read_text()), json.loads(old_path.read_text())
    correction = current.pop('imu_correction', None)
    return bool(isinstance(correction, dict)
                and correction.get('source_manifest_sha256') == previous['input_manifest_sha256']
                and correction.get('timestamps_changed') is False
                and current == old)


def _visual_camera(directory, selection):
    """Read the actual rectified calibration, independently of selection K."""
    export = Path(selection['dataset']).resolve()
    paths = [directory/'camera.yaml', export/'orbslam3.yaml']
    if any(sha256(p) != selection['calibration_sha256'] for p in paths):
        raise ValueError('Actual camera.yaml/export calibration hash mismatch')
    camera = cv2.FileStorage(str(paths[0]), cv2.FILE_STORAGE_READ)
    try:
        if not camera.isOpened() or camera.getNode('Camera.type').string() != 'Rectified':
            raise ValueError('Calibrated reuse requires an actual Rectified camera.yaml')
        K = np.array([[camera.getNode('Camera1.fx').real(), 0, camera.getNode('Camera1.cx').real()],
                      [0, camera.getNode('Camera1.fy').real(), camera.getNode('Camera1.cy').real()], [0, 0, 1]])
        width, height = [int(camera.getNode('Camera.'+key).real()) for key in ('width', 'height')]
        baseline = camera.getNode('Stereo.b').real()
    finally:
        camera.release()
    if (min(width, height, baseline, K[0, 0], K[1, 1]) <= 0 or not np.isfinite(K).all()
            or not np.isfinite(baseline) or not np.array_equal(K, selection['K'])
            or (width, height, baseline) != (selection['width'], selection['height'], selection['baseline_m'])):
        raise ValueError('Selection visual calibration differs from actual camera.yaml')
    return {'K': K.tolist(), 'width': width, 'height': height, 'baseline_m': baseline}


def _export_index(directory, manifest):
    """Bind timestamps and selection paths to the actual raw exposure index."""
    shift = round(float(manifest['camera']['camera_timeshift_s'])*1e9)
    result = {}
    with (directory/'stereo.csv').open() as stream:
        for row in csv.DictReader(stream):
            raw, stamp = int(row['raw_stamp_ns']), int(row['stamp_ns'])
            if stamp != raw+shift:
                raise ValueError('Export exposure timestamps are inconsistent with the declared one-time shift')
            pair = tuple(str((directory/row[side]).resolve(strict=True)) for side in ('left', 'right'))
            if pair in result:
                raise ValueError('Duplicate image pair in source exposure index')
            result[pair] = (raw, stamp)
    if not result:
        raise ValueError('Empty source exposure index')
    return result


def _export_lineage(directory, expected_hash):
    """Follow verified parent manifests; do not trust correction labels alone."""
    lineage, seen = [], set()
    while True:
        directory = directory.resolve(strict=True)
        manifest_path = directory/'export_manifest.json'
        actual = sha256(manifest_path)
        if actual != expected_hash or actual in seen:
            raise ValueError('Export lineage manifest mismatch or cycle')
        seen.add(actual)
        manifest = json.loads(manifest_path.read_text())
        if manifest.get('image_encoding') != 'rectified BGR PNG' or not manifest.get('bag'):
            raise ValueError('Need explicit recording identity and rectified BGR source images')
        if (manifest.get('bag_report', {}).get('bag', manifest['bag']) != manifest['bag']
                or sha256(directory/'source_calibration.yaml') != manifest['settings_sha256']):
            raise ValueError('Export recording or source calibration identity mismatch')
        index = _export_index(directory, manifest)
        lineage.append({'directory': directory, 'sha256': actual, 'manifest': manifest, 'index': index})
        update = manifest.get('calibration_update') or manifest.get('imu_correction')
        if update is None:
            break
        if not isinstance(update, dict) or not update.get('source_export') or not update.get('source_manifest_sha256'):
            raise ValueError('Unverifiable calibration/IMU lineage')
        parent = Path(update['source_export']).resolve(strict=True)
        for name in ('imu.csv', 'stereo.csv', 'source_calibration.yaml', 'orbslam3.yaml'):
            if update.get('source_files_sha256', {}).get(name) != sha256(parent/name):
                raise ValueError('Source file changed in export lineage: '+name)
        directory, expected_hash = parent, update['source_manifest_sha256']
    recording = lineage[0]['manifest']['bag']
    raw_pairs = {pair: value[0] for pair, value in lineage[0]['index'].items()}
    for entry in lineage:
        if (entry['manifest']['bag'] != recording
                or {pair: value[0] for pair, value in entry['index'].items()} != raw_pairs):
            raise ValueError('Export lineage changed recording or actual raw image-pair identities')
    return lineage


def reuse_calibrated_images(output, previous, settings, checkpoint):
    """Reuse only exact image pairs across verified IMU/time recalibration.

    Legacy caches have no historical image digests. For them we require the
    same resolved source files, unchanged mtime AND ctime predating inference,
    and a verified common export ancestor. Digests captured now are explicitly
    adoption-time evidence, not retroactive proof of the original bytes.
    """
    selection = json.loads((output/'selection.json').read_text())
    old = json.loads((previous/'selection.json').read_text())
    status = json.loads((previous/'DepthStatus.json').read_text())
    if (sha256(checkpoint) != settings['checkpoint_sha256']
            or status['selection_sha256'] != sha256(previous/'selection.json')
            or any(status.get(k) != v for k, v in settings.items() if k != 'selection_sha256')):
        raise ValueError('Depth reuse model/checkpoint/options differ')
    visual, old_visual = _visual_camera(output, selection), _visual_camera(previous, old)
    if visual != old_visual:
        raise ValueError('Rectified intrinsics, dimensions or stereo baseline changed')
    current_lineage = _export_lineage(Path(selection['dataset']), selection['input_manifest_sha256'])
    old_lineage = _export_lineage(Path(old['dataset']), old['input_manifest_sha256'])
    shared = {x['sha256'] for x in current_lineage} & {x['sha256'] for x in old_lineage}
    if (not shared or current_lineage[0]['manifest']['bag'] != old_lineage[0]['manifest']['bag']
            or {p: v[0] for p, v in current_lineage[0]['index'].items()}
               != {p: v[0] for p, v in old_lineage[0]['index'].items()}):
        raise ValueError('Different recording or no verified common exposure lineage')
    for entry, expected in ((current_lineage[0], visual), (old_lineage[0], old_visual)):
        camera = entry['manifest']['camera']
        if any(camera[k] != value for k, value in expected.items()):
            raise ValueError('Export manifest visual camera disagrees with actual calibration')
    def frames_by_pair(meta, index):
        frames = {}
        for frame in meta['frames']:
            pair = tuple(str(Path(frame[side]).resolve(strict=True)) for side in ('left', 'right'))
            if pair not in index or frame['stamp_ns'] != index[pair][1] or pair in frames:
                raise ValueError('Selection frame does not identify a unique source exposure')
            frames[pair] = frame
        return frames
    current_frames = frames_by_pair(selection, current_lineage[0]['index'])
    old_frames = frames_by_pair(old, old_lineage[0]['index'])
    config = checkpoint.parent/'cfg.yaml'
    config_sha = sha256(config)
    old_input = previous/'DepthInput.json'
    if json.loads(old_input.read_text()) != {k: status[k] for k in settings}:
        raise ValueError('Source DepthInput/settings disagree with completed status')
    historical_path = previous/'DepthImageProvenance.json'
    historical = json.loads(historical_path.read_text()) if historical_path.exists() else {}
    if historical and (historical.get('selection_sha256') != sha256(previous/'selection.json')
                       or historical.get('model_config_sha256') != config_sha
                       or historical.get('checkpoint_sha256') != settings['checkpoint_sha256']):
        raise ValueError('Historical image/model provenance belongs to different inputs')
    new_path = output/'DepthImageProvenance.json'
    provenance = json.loads(new_path.read_text()) if new_path.exists() else {
        'version': 1, 'selection_sha256': settings['selection_sha256'],
        'checkpoint_sha256': settings['checkpoint_sha256'], 'model_config_sha256': config_sha, 'frames': {}}
    if any(provenance[k] != value for k, value in (
            ('selection_sha256', settings['selection_sha256']),
            ('checkpoint_sha256', settings['checkpoint_sha256']), ('model_config_sha256', config_sha))):
        raise ValueError('Destination provenance belongs to different inputs')
    completed = {f['id'] for f in status['frames']}
    plan, records = [], []
    for pair, frame in current_frames.items():
        source = old_frames.get(pair)
        if source is None:
            continue
        if source['id'] not in completed:
            raise ValueError('Source exposure is absent from completed depth status')
        depths = [previous/'raw_depth'/(source['id']+'_'+s+'.npy') for s in ('left', 'right')]
        cutoff = min(old_input.stat().st_mtime_ns, *(p.stat().st_mtime_ns for p in depths))
        prior = historical.get('frames', {}).get(source['id'])
        if not prior and max(config.stat().st_mtime_ns, config.stat().st_ctime_ns) >= cutoff:
            raise ValueError('Legacy model cfg.yaml changed after cached inference')
        image_hashes, depth_hashes = [], []
        for i, (image_name, depth) in enumerate(zip(pair, depths)):
            image_path = Path(image_name)
            before = image_path.stat()
            digest = sha256(image_path)
            after = image_path.stat()
            if (before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (after.st_size, after.st_mtime_ns, after.st_ctime_ns):
                raise ValueError('Source image changed while validating cache')
            if prior:
                if prior['image_paths'][i] != image_name or prior['image_sha256'][i] != digest:
                    raise ValueError('Source image differs from historical cache provenance')
            elif max(after.st_mtime_ns, after.st_ctime_ns) >= cutoff:
                raise ValueError('Legacy source image changed after cached inference; no historical digest exists')
            decoded = cv2.imread(image_name)
            if decoded is None or decoded.shape != (visual['height'], visual['width'], 3):
                raise ValueError('Actual source image dimensions/encoding mismatch')
            values = np.load(depth, mmap_mode='r', allow_pickle=False)
            if values.shape != (visual['height'], visual['width']) or not np.isfinite(values).all() or (values < 0).any():
                raise ValueError('Invalid source cached depth')
            depth_digest = sha256(depth)
            if prior and prior['depth_sha256'][i] != depth_digest:
                raise ValueError('Cached depth changed after provenance was recorded')
            target = output/'raw_depth'/(frame['id']+'_'+('left', 'right')[i]+'.npy')
            if target.exists() and sha256(target) != depth_digest:
                raise ValueError('Conflicting existing destination depth')
            image_hashes.append(digest); depth_hashes.append(depth_digest)
            plan.append((depth, target))
        record = {'id': frame['id'], 'source_id': source['id'], 'image_paths': list(pair),
                  'image_sha256': image_hashes, 'depth_sha256': depth_hashes,
                  'raw_stamp_ns': current_lineage[0]['index'][pair][0],
                  'source_corrected_stamp_ns': source['stamp_ns'], 'corrected_stamp_ns': frame['stamp_ns'],
                  'evidence': 'historical_image_hashes' if prior else 'legacy_unchanged_source_metadata_and_verified_export_lineage',
                  'historical_image_hash_available': bool(prior), 'legacy_files_precede_ns': cutoff}
        provenance['frames'][frame['id']] = record
        records.append(record)
    # No mutations until every selected reuse candidate validates.
    for source, target in plan:
        if not target.exists():
            os.link(source, target)
    save_json(new_path, provenance)
    return {'source': str(previous), 'source_selection_sha256': sha256(previous/'selection.json'),
            'policy': 'exact rectified image pairs across verified IMU/time calibration lineage',
            'matched_pairs': len(records), 'shared_manifest_sha256': sorted(shared),
            'visual_camera': visual, 'model_config_sha256': config_sha, 'frames': records,
            'legacy_limit': 'Current digests are adoption-time checks. Legacy prediction-time image hashes do not exist; acceptance additionally requires identical resolved source files and unchanged mtime/ctime preceding cache inference.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--iterations', type=int, default=24)
    parser.add_argument('--reuse-depth', type=Path, help='Reuse verified pairs from an earlier selection of the same recording and atlas')
    parser.add_argument('--reuse-exposure-depth', type=Path,
                        help='Reuse pose-independent stereo predictions after atlas refinement; require identical recording, calibration and exposures')
    parser.add_argument('--reuse-calibrated-images', type=Path, action='append',
                        help='Explicitly reuse identical image pairs across verified IMU/time recalibration; repeat for additional completed cache sources')
    parser.add_argument('--cached-only', action='store_true',
                        help='Require all verified raw depths to exist; validate and finish without loading a GPU model')
    parser.add_argument('--reuse-only', action='store_true',
                        help='Populate matching raw-depth caches without GPU inference; does not mark missing depth complete')
    parser.add_argument('--near', type=float, default=.25)
    parser.add_argument('--far', type=float, default=10.)
    parser.add_argument('--expected-sha256', default='60e79bde9c6a00acea551625ff814fe06e5a6806e2c0c9829baee248de87c5f1')
    args = parser.parse_args()
    if args.reuse_only and (args.cached_only or not (args.reuse_depth or args.reuse_exposure_depth or args.reuse_calibrated_images)):
        parser.error('--reuse-only requires one reuse source and cannot be combined with --cached-only')
    if not 0 < args.near < args.far or args.iterations < 1:
        raise ValueError('Invalid depth range or inference iterations')
    output = args.dataset.resolve()
    selection = json.loads((output/'selection.json').read_text())
    weights_sha = sha256(args.checkpoint)
    if weights_sha != args.expected_sha256:
        raise ValueError('Checkpoint checksum mismatch; refuse to load an unverified pickle')
    settings = {'selection_sha256': sha256(output/'selection.json'), 'checkpoint_sha256': weights_sha,
                'iterations': args.iterations, 'near_m': args.near, 'far_m': args.far,
                'model': 'FoundationStereo ViT-L', 'left_right_check': True}
    if (output/'DepthInput.json').exists():
        if json.loads((output/'DepthInput.json').read_text()) != settings:
            raise ValueError('Existing depth cache uses different inputs/settings')
    save_json(output/'DepthInput.json', settings)
    if sum(bool(value) for value in (args.reuse_depth, args.reuse_exposure_depth, args.reuse_calibrated_images)) > 1:
        raise ValueError('Choose one depth reuse policy')
    if args.reuse_calibrated_images:
        reports = [reuse_calibrated_images(output, previous.resolve(), settings, args.checkpoint.resolve())
                   for previous in args.reuse_calibrated_images]
        save_json(output/'DepthReuse.json', {'policy': 'verified_calibrated_image_pairs', 'sources': reports})
    if args.reuse_depth or args.reuse_exposure_depth:
        previous = (args.reuse_depth or args.reuse_exposure_depth).resolve()
        old_selection = json.loads((previous/'selection.json').read_text())
        old_status = json.loads((previous/'DepthStatus.json').read_text())
        if (old_status['selection_sha256'] != sha256(previous/'selection.json')
                or any(old_status[k] != v for k, v in settings.items() if k != 'selection_sha256')
                or selection['calibration_sha256'] != old_selection['calibration_sha256']
                or (args.reuse_depth and selection['input_manifest_sha256'] != old_selection['input_manifest_sha256'])
                or (args.reuse_exposure_depth and not same_exposure_export(selection, old_selection))
                or (args.reuse_depth and any(selection[k] != old_selection[k] for k in ('atlas_sha256', 'trajectory_sha256')))):
            raise ValueError('Depth reuse requires identical input, calibration, model and settings; strict reuse also requires the same atlas/poses')
        old_frames = {f['stamp_ns']: f for f in old_selection['frames']}
        for frame in selection['frames']:
            old = old_frames.get(frame['stamp_ns'])
            if old is None:
                continue
            if any(Path(frame[k]).resolve() != Path(old[k]).resolve() for k in ('left', 'right')) or (args.reuse_depth and frame['Twc_cv'] != old['Twc_cv']):
                raise ValueError('Exposure or pose changed')
            for side in ('left', 'right'):
                target = output/'raw_depth'/(frame['id']+'_'+side+'.npy')
                if not target.exists():
                    os.link(previous/'raw_depth'/(old['id']+'_'+side+'.npy'), target)
        save_json(output/'DepthReuse.json', dict(source=str(previous),
            source_selection_sha256=sha256(previous/'selection.json'),
            policy='pose-independent stereo predictions from identical calibrated exposures' if args.reuse_exposure_depth else 'identical atlas and exposures'))
    if args.reuse_only:
        cached = sum(all((output/'raw_depth'/(f['id']+'_'+s+'.npy')).is_file()
                         for s in ('left', 'right')) for f in selection['frames'])
        print(f'Prepared {cached}/{len(selection["frames"])} stereo depth pairs; remaining pairs require inference', flush=True)
        return
    if args.cached_only:
        started = time.monotonic()
        stats = []
        for frame in selection['frames']:
            paths = [output/'raw_depth'/(frame['id']+'_'+side+'.npy') for side in ('left', 'right')]
            if not all(p.is_file() for p in paths):
                raise ValueError(f'Cached-only depth missing exposure {frame["id"]}; run inference separately')
            values = [np.load(p, allow_pickle=False) for p in paths]
            if any(d.shape != (selection['height'], selection['width']) or not np.isfinite(d).all()
                   or (d < 0).any() for d in values):
                raise ValueError('Invalid cached depth')
            stats.append({'id': frame['id'], 'valid_fraction': [float(np.mean(d > 0)) for d in values]})
        if not stats or np.mean([s['valid_fraction'][0] for s in stats]) < .01:
            raise ValueError('Cached stereo depth contains too little valid geometry')
        save_json(output/'DepthStatus.json', {**settings, 'keyframes': len(stats), 'views': 2*len(stats),
            'elapsed_s': time.monotonic()-started, 'cached_only': True, 'frames': stats})
        print(f'Validated {len(stats)} cached stereo pairs without GPU inference', flush=True)
        return
    import torch
    from omegaconf import OmegaConf
    import timm
    sys.path.insert(0, str(args.repo.resolve()))
    from core.foundation_stereo import FoundationStereo
    from core.utils.utils import InputPadder
    torch.set_num_threads(4)
    torch.manual_seed(73)
    cfg = OmegaConf.load(args.checkpoint.parent/'cfg.yaml')
    cfg.vit_size = 'vitl'
    cfg.valid_iters = args.iterations
    cfg.mixed_precision = True
    # The checked checkpoint supplies every parameter (strict=True below).
    # Avoid downloading an ImageNet initialization that would be overwritten.
    create_model = timm.create_model
    def without_pretraining(*positional, **keywords):
        keywords['pretrained'] = False
        return create_model(*positional, **keywords)
    with patch('timm.create_model', side_effect=without_pretraining):
        model = FoundationStereo(cfg)
    # Only the exact checksum above is allowed; upstream includes OmegaConf metadata.
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    model.load_state_dict(checkpoint['model'], strict=True)
    del checkpoint
    model = model.cuda().eval()
    K = np.asarray(selection['K'])

    def infer(left, right):
        a, b = [torch.from_numpy(np.ascontiguousarray(im)).cuda().float().permute(2, 0, 1)[None]
                for im in (left, right)]
        padder = InputPadder(a.shape, divis_by=32, force_square=False)
        a, b = padder.pad(a, b)
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.float16):
            disp = model(a, b, iters=args.iterations, test_mode=True)
        return padder.unpad(disp.float()).squeeze().cpu().numpy()

    started = time.monotonic()
    stats = []
    for i, frame in enumerate(selection['frames']):
        paths = [output/'raw_depth'/(frame['id']+'_'+side+'.npy') for side in ('left', 'right')]
        if not all(p.exists() for p in paths):
            left, right = [cv2.cvtColor(cv2.imread(frame[side]), cv2.COLOR_BGR2RGB) for side in ('left', 'right')]
            if left.shape[:2] != (selection['height'], selection['width']) or right.shape != left.shape:
                raise ValueError('Unexpected stereo image size')
            dl = infer(left, right)
            dr = infer(right[:, ::-1], left[:, ::-1])[:, ::-1].copy()
            depths = stereo_depth(dl, dr, K, selection['baseline_m'], args.near, args.far)
            for path, depth in zip(paths, depths):
                with path.with_suffix('.tmp').open('wb') as f:
                    np.save(f, depth)
                path.with_suffix('.tmp').replace(path)
        values = [np.load(p) for p in paths]
        if any(d.shape != (selection['height'], selection['width']) or not np.isfinite(d).all() for d in values):
            raise ValueError('Invalid cached depth')
        stats.append({'id': frame['id'], 'valid_fraction': [float(np.mean(d > 0)) for d in values]})
        if i % 10 == 0 or i == len(selection['frames'])-1:
            print(f'Depth {i+1}/{len(selection["frames"])}: valid={stats[-1]["valid_fraction"]}, elapsed={time.monotonic()-started:.1f}s', flush=True)
    if np.mean([s['valid_fraction'][0] for s in stats]) < .01:
        raise ValueError('Stereo consistency rejected almost all depth; inspect inference/calibration')
    save_json(output/'DepthStatus.json', {**settings, 'keyframes': len(stats), 'views': 2*len(stats),
                                        'elapsed_s': time.monotonic()-started, 'frames': stats})


if __name__ == '__main__':
    main()
