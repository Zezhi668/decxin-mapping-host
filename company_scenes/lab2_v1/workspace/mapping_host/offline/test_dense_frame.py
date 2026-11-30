"""Projective invariance and provenance checks for registered dense rendering."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from dense_frame import camera_in_dense_frame, load_dense_registration
from registration import SimilarityTransform


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class DenseFrameTest(unittest.TestCase):
    def setUp(self):
        self.registration = SimilarityTransform(1.7,
            Rotation.from_euler('xyz', [.35, -.2, .55]).as_matrix(), np.array([2.4, -1.3, .8]))
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.bundle = Path(self.temporary.name)
        files = {
            'atlas/Map.osa': b'frozen descriptor atlas',
            'gaussian/point_cloud.ply': b'immutable Gaussian asset fixture',
            'poses/keyframes.txt': b'reference trajectory fixture',
            'poses/dense_keyframes.txt': b'dense trajectory fixture',
        }
        for name, value in files.items():
            path = self.bundle/name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(value)
        self.manifest = dict(bundle_id=digest(self.bundle/'atlas/Map.osa'),
            registration='reports/Registration.json',
            artifacts={name: dict(sha256=digest(self.bundle/name)) for name in files})
        self.report = dict(accepted=True, atlas_sha256=self.manifest['bundle_id'],
            dense_ply_sha256=self.manifest['artifacts']['gaussian/point_cloud.ply']['sha256'],
            inputs={key: dict(sha256=self.manifest['artifacts'][name]['sha256']) for key, name in (
                ('reference_trajectory', 'poses/keyframes.txt'), ('dense_trajectory', 'poses/dense_keyframes.txt'))},
            transform=self.registration.as_dict())
        self.write_report(self.report)

    def write_report(self, report):
        path = self.bundle/self.manifest['registration']
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report))
        self.manifest['artifacts'][self.manifest['registration']] = dict(sha256=digest(path))

    def load(self):
        return load_dense_registration(self.bundle, self.manifest, 'gaussian/point_cloud.ply')

    def test_nonidentity_camera_projection_depth_and_ray_roundtrip(self):
        registration = self.load()
        reference_camera = np.eye(4)
        reference_camera[:3, :3] = Rotation.from_euler('zyx', [-.4, .15, .2]).as_matrix()
        reference_camera[:3, 3] = [-.8, 1.9, .6]
        dense_camera = camera_in_dense_frame(reference_camera, registration)
        # Include noncentral pixels: optical-axis depth differs from ray range.
        camera_points = np.array([[0., 0., 2.8], [.7, -.25, 3.5], [-.3, .8, 1.4]])
        reference_points = camera_points @ reference_camera[:3, :3].T + reference_camera[:3, 3]
        dense_points = registration.transform_positions(reference_points)
        recovered_dense_camera_points = (dense_points-dense_camera[:3, 3]) @ dense_camera[:3, :3]
        np.testing.assert_allclose(recovered_dense_camera_points, registration.scale*camera_points, atol=1e-12)
        K = np.array([[422., 0., 322.75], [0., 422., 260.9], [0., 0., 1.]])
        pixels_reference = (camera_points @ K.T)[:, :2]/camera_points[:, 2, None]
        pixels_dense = (recovered_dense_camera_points @ K.T)[:, :2]/recovered_dense_camera_points[:, 2, None]
        np.testing.assert_allclose(pixels_dense, pixels_reference, atol=1e-11)
        np.testing.assert_allclose(recovered_dense_camera_points[:, 2]/registration.scale,
                                   camera_points[:, 2], atol=1e-12)
        np.testing.assert_allclose(dense_camera[:3, :3].T @ dense_camera[:3, :3], np.eye(3), atol=1e-12)
        self.assertAlmostEqual(np.linalg.det(dense_camera[:3, :3]), 1.)

        # Shift-click constructs a camera whose optical axis follows the ray.
        ray_origin = reference_camera[:3, 3]
        ray_direction = reference_points[1]-ray_origin
        ray_direction /= np.linalg.norm(ray_direction)
        right = np.cross(ray_direction, [0., 0., 1.]); right /= np.linalg.norm(right)
        ray_camera = np.eye(4)
        ray_camera[:3, :3] = np.stack([right, np.cross(ray_direction, right), ray_direction], axis=1)
        ray_camera[:3, 3] = ray_origin
        dense_ray_camera = camera_in_dense_frame(ray_camera, registration)
        dense_axis_depth = ((dense_points[1]-dense_ray_camera[:3, 3]) @ dense_ray_camera[:3, :3])[2]
        selected_reference_point = ray_origin+ray_direction*(dense_axis_depth/registration.scale)
        np.testing.assert_allclose(selected_reference_point, reference_points[1], atol=1e-12)

        # Native dense poses shown as recorded views return to reference metres.
        np.testing.assert_allclose(registration.inverse_positions(dense_camera[:3, 3]), reference_camera[:3, 3], atol=1e-12)
        np.testing.assert_allclose(registration.inverse_rotations(dense_camera[:3, :3]), reference_camera[:3, :3], atol=1e-12)
        # SH directions remain in the model's original dense coordinates.
        view_reference = reference_camera[:3, 3]-reference_points[1]
        view_dense = dense_camera[:3, 3]-dense_points[1]
        np.testing.assert_allclose(view_dense/np.linalg.norm(view_dense),
            registration.rotation @ (view_reference/np.linalg.norm(view_reference)), atol=1e-12)

    def test_integer_input_does_not_truncate_rotation_or_position(self):
        pose = camera_in_dense_frame(np.eye(4, dtype=int), self.registration)
        np.testing.assert_allclose(pose[:3, :3], self.registration.rotation, atol=1e-12)
        np.testing.assert_allclose(pose[:3, 3], self.registration.translation, atol=1e-12)

    def test_rejects_nonrigid_or_nonfinite_rendering_camera(self):
        invalid = [np.eye(3), np.diag([1., 1., -1., 1.]), np.diag([1.7, 1.7, 1.7, 1.])]
        nonfinite = np.eye(4); nonfinite[0, 3] = float('nan'); invalid.append(nonfinite)
        for pose in invalid:
            with self.subTest(pose=pose):
                with self.assertRaisesRegex(ValueError, 'rigid'):
                    camera_in_dense_frame(pose, self.registration)

    def test_rejects_modified_camera_files_and_conflicting_atlas_identity(self):
        for name in ('poses/keyframes.txt', 'poses/dense_keyframes.txt'):
            with self.subTest(name=name):
                path = self.bundle/name
                original = path.read_bytes()
                path.write_bytes(original+b' changed camera')
                with self.assertRaisesRegex(ValueError, 'checksum'):
                    self.load()
                path.write_bytes(original)
        self.manifest['artifacts']['atlas/Map.osa']['sha256'] = '0'*64
        with self.assertRaisesRegex(ValueError, 'does not match'):
            self.load()

    def test_rejects_registration_hash_and_input_identity_mismatches(self):
        path = self.bundle/self.manifest['registration']
        path.write_text(path.read_text()+' ')
        with self.assertRaisesRegex(ValueError, 'checksum'):
            self.load()
        for field in ('atlas_sha256', 'dense_ply_sha256', 'reference_trajectory', 'dense_trajectory'):
            with self.subTest(field=field):
                report = copy.deepcopy(self.report)
                if field in report:
                    report[field] = '0'*64
                else:
                    report['inputs'][field]['sha256'] = '0'*64
                self.write_report(report)
                with self.assertRaisesRegex(ValueError, 'does not match'):
                    self.load()

    def test_rejects_failed_or_invalid_registration_report(self):
        for accepted in (False, 'false', 1):
            with self.subTest(accepted=accepted):
                report = copy.deepcopy(self.report); report['accepted'] = accepted
                self.write_report(report)
                with self.assertRaises(ValueError):
                    self.load()
        for scale in (0., -1., float('nan')):
            with self.subTest(scale=scale):
                report = copy.deepcopy(self.report); report['transform']['scale'] = scale
                self.write_report(report)
                with self.assertRaises(ValueError):
                    self.load()
        report = copy.deepcopy(self.report)
        report['transform']['rotation'] = np.diag([1., 1., -1.]).tolist()
        self.write_report(report)
        with self.assertRaises(ValueError):
            self.load()
        report = copy.deepcopy(self.report)
        report['transform']['direction'] = 'p_reference = scale * R * p_dense + t'
        self.write_report(report)
        with self.assertRaises(ValueError):
            self.load()
        report = copy.deepcopy(self.report)
        report['rejection_reasons'] = ['heldout_position_max']
        self.write_report(report)
        with self.assertRaises(ValueError):
            self.load()

    def test_legacy_bundle_uses_identity_and_rejects_traversal(self):
        manifest = dict(self.manifest); manifest.pop('registration')
        registration = load_dense_registration(self.bundle, manifest, 'gaussian/point_cloud.ply')
        np.testing.assert_array_equal(registration.rotation, np.eye(3))
        self.assertEqual(registration.scale, 1.)
        for path in ('../Registration.json', '/tmp/Registration.json', '', False, 3):
            with self.subTest(path=path):
                self.manifest['registration'] = path
                with self.assertRaisesRegex(ValueError, 'path'):
                    self.load()


if __name__ == '__main__':
    unittest.main()
