#!/usr/bin/env python3
"""Operator: package reviewed fixed-pose 3DGS into a registerable live scene.

No training is performed here. Accepted registration, immutable SI provenance,
Gaussian review, a measured trajectory-derived route, and the same validator
used by demo_scene register/check are all required. Existing bundles/catalogs
are never replaced by this command.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.prepare_company_reconstruction import scene_id
from mapping_host.mission.extract_demo_route import extract
from mapping_host.mission.scenes import sha, validate_scene


def finish(reference, dense_run, vocabulary, output, scene, start, end, *, origin_ns=None,
           max_segment=2., tolerance=.15):
    reference, dense_run, vocabulary, output = [Path(p).expanduser().resolve()
                                               for p in (reference, dense_run, vocabulary, output)]
    scene_id(scene)
    if output.exists():
        raise ValueError('Choose a new bundle directory; existing bundles are preserved')
    if not 0 <= start < end:
        raise ValueError('Choose --start/--end from the actual recording')
    native, dataset = reference/'native', reference/'dataset'
    status = json.loads((dense_run/'RunStatus.json').read_text())
    review = json.loads((dense_run/'Review.json').read_text())
    frame = review['frame_verification']
    if (status.get('pose_optimization') is not False or review.get('pose_frame_consistent') is not True
            or frame.get('world_scale') != 1. or frame.get('max_camera_matrix_difference', float('inf')) > 2e-6):
        raise ValueError('This finishing workflow requires reviewed fixed SI poses with unchanged world coordinates')
    provenance = json.loads((native/'SIImport.json').read_text())
    if provenance.get('vocabulary_sha256') != sha(vocabulary):
        raise ValueError('Vocabulary differs from the SI reference runtime, or its creation identity is missing')
    mid, kid = provenance['map_id'], provenance['init_kf_id']
    stem = f'map_{mid}_{kid}'
    inputs = json.loads((dataset/'export_manifest.json').read_text())
    if origin_ns is None:
        origin_ns = inputs.get('recording_first_covered_exposure_shifted_ns')
    if not isinstance(origin_ns, int):
        raise ValueError('Old export lacks the recording origin; supply measured --recording-origin-ns in shifted SI clock')
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.finish-scene-', dir=output.parent) as td:
        staging = Path(td)
        registration = staging/'Registration.json'
        subprocess.run([sys.executable, str(ROOT/'mapping_host/register_dense_reference.py'),
            '--reference-trajectory', str(native/(stem+'_KeyFrameTrajectory.txt')),
            '--dense-trajectory', str(dense_run/'InputKeyFrameTrajectory.txt'),
            '--atlas', str(native/'Map.osa'), '--dense-ply', str(dense_run/'point_cloud.ply'),
            '--verify-identity', '--output', str(registration)], check=True, cwd=ROOT)
        # Use an isolated workspace so final validation has exactly the same
        # maps/<bundle> path semantics as the company, without editing its catalog.
        bundle = staging/'maps'/output.name
        subprocess.run([sys.executable, str(ROOT/'mapping_host/package_reference.py'), str(native),
            '--dataset', str(dataset), '--dense-run', str(dense_run), '--vocabulary', str(vocabulary),
            '--registration', str(registration), '--scene-id', scene, '--output', str(bundle)],
            check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
        extract(bundle, bundle/'trajectories/demo', scene, origin_ns, start, end, max_segment, tolerance)
        # Bind route evidence in the main manifest as well as RouteManifest.
        manifest_path = bundle/'reference_bundle.json'
        manifest = json.loads(manifest_path.read_text())
        for path in (bundle/'trajectories/demo').iterdir():
            if path.is_file():
                manifest['artifacts'][str(path.relative_to(bundle))] = dict(sha256=sha(path), bytes=path.stat().st_size)
        manifest_path.write_text(json.dumps(manifest, indent=2, allow_nan=False)+'\n')
        entry = dict(bundle='maps/'+output.name, live_only=True)
        checked = validate_scene(entry, staging, vocabulary, require_recording=False)
        (bundle/'ReturnReady.json').write_text(json.dumps(dict(scene=scene,
            reference_bundle_sha256=sha(manifest_path), vocabulary_sha256=sha(vocabulary),
            atlas_sha256=manifest['bundle_id'], gaussians=checked['model']['gaussians'],
            waypoints=len(checked['route']['waypoints']), live_scene_validation_passed=True,
            physical_relocalization_tested=False, catalog_changed=False), indent=2)+'\n')
        # Human-usable transfer checksums include the manifest and route proofs.
        paths = sorted(p for p in bundle.rglob('*') if p.is_file())
        (bundle/'SHA256SUMS').write_text(''.join(sha(p)+'  '+str(p.relative_to(bundle))+'\n' for p in paths))
        bundle.rename(output)
    return dict(scene=scene, bundle=str(output), live_scene_validation_passed=True,
                gaussians=checked['model']['gaussians'], waypoints=len(checked['route']['waypoints']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path, required=True, help='reference/ from prepare_company_reconstruction.py')
    parser.add_argument('--dense-run', type=Path, required=True, help='Reviewed experiment/model/ from run_pipeline.sh')
    parser.add_argument('--vocabulary', type=Path, required=True, help='Same ORBvoc.txt as company SI runtime')
    parser.add_argument('--scene', type=scene_id, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--start', type=float, required=True, help='Route trim seconds from first IMU-covered exposure')
    parser.add_argument('--end', type=float, required=True)
    parser.add_argument('--recording-origin-ns', type=int, help='For old exports only: measured shifted-clock exposure origin')
    parser.add_argument('--max-segment', type=float, default=2.)
    parser.add_argument('--tolerance', type=float, default=.15)
    args = parser.parse_args()
    result = finish(args.reference, args.dense_run, args.vocabulary, args.output, args.scene,
                    args.start, args.end, origin_ns=args.recording_origin_ns,
                    max_segment=args.max_segment, tolerance=args.tolerance)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    try:
        main()
    except (ValueError, OSError, KeyError, subprocess.CalledProcessError) as error:
        sys.exit('Company reconstruction finish failed: '+str(error))
