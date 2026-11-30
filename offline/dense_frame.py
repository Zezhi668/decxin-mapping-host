"""Load a hash-verified registration while keeping mission coordinates metric."""
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from registration import SimilarityTransform
from package_reference import sha256


def load_dense_registration(bundle, manifest, map_asset):
    bundle = Path(bundle)
    name = manifest.get('registration')
    if name is None:
        return SimilarityTransform(1., np.eye(3), np.zeros(3))
    if not isinstance(name, str) or not name:
        raise ValueError('Invalid reference registration path')
    path = Path(name)
    if path.is_absolute() or '..' in path.parts:
        raise ValueError('Invalid reference registration path')
    if sha256(bundle/path) != manifest['artifacts'][name]['sha256']:
        raise ValueError('Registration report checksum mismatch')
    report = json.loads((bundle/path).read_text())
    if (report.get('accepted') is not True or report.get('rejection_reasons')
            or report['atlas_sha256'] != manifest['bundle_id']
            or manifest['artifacts']['atlas/Map.osa']['sha256'] != manifest['bundle_id']
            or report['dense_ply_sha256'] != manifest['artifacts'][map_asset]['sha256']
            or report['inputs']['reference_trajectory']['sha256'] != manifest['artifacts']['poses/keyframes.txt']['sha256']
            or report['inputs']['dense_trajectory']['sha256'] != manifest['artifacts']['poses/dense_keyframes.txt']['sha256']):
        raise ValueError('Dense registration does not match this reference bundle')
    registration = SimilarityTransform.from_dict(report['transform'])
    if report['transform'].get('direction') != registration.as_dict()['direction']:
        raise ValueError('Dense registration has an invalid transform direction')
    # These small pose files establish the actual camera assets, rather than
    # trusting a matching pair of hashes written only into JSON metadata.
    for name in ('poses/keyframes.txt', 'poses/dense_keyframes.txt'):
        if sha256(bundle/name) != manifest['artifacts'][name]['sha256']:
            raise ValueError('Dense registration camera trajectory checksum mismatch')
    return registration


def camera_in_dense_frame(reference_camera, registration):
    pose = np.asarray(reference_camera, dtype=float).copy()
    if (pose.shape != (4, 4) or not np.isfinite(pose).all()
            or not np.allclose(pose[3], [0., 0., 0., 1.], atol=1e-8, rtol=0)
            or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-7, rtol=0)
            or abs(np.linalg.det(pose[:3, :3])-1.) > 1e-7):
        raise ValueError('Rendering camera must be a finite rigid camera-to-reference pose')
    pose[:3, :3] = registration.transform_rotations(pose[:3, :3])
    pose[:3, 3] = registration.transform_positions(pose[:3, 3])
    return pose
