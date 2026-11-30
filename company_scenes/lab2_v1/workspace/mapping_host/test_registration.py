"""Known-transform and drift rejection checks for dense/reference registration."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from registration import SimilarityTransform, Trajectory, estimate_registration, load_tum, match_poses


def make_trajectory(count=100):
    poses = np.tile(np.eye(4), (count, 1, 1))
    poses[:, 0, 3] = np.linspace(0, 5, count)  # Collinear positions deliberately.
    poses[:, :3, :3] = Rotation.from_euler('z', np.linspace(-.5, .5, count)[:, None]).as_matrix()
    stamps = 1793435387000000000+np.arange(count, dtype=np.int64)*100000000
    return Trajectory(stamps, poses)


def transformed(trajectory, transform):
    poses = trajectory.camera_to_world.copy()
    poses[:, :3, 3] = transform.transform_positions(poses[:, :3, 3])
    poses[:, :3, :3] = transform.transform_rotations(poses[:, :3, :3])
    return Trajectory(trajectory.stamp_ns, poses)


def write_tum(path, trajectory):
    quaternions = Rotation.from_matrix(trajectory.camera_to_world[:, :3, :3]).as_quat()
    with path.open('w') as stream:
        for stamp, pose, quaternion in zip(trajectory.stamp_ns, trajectory.camera_to_world, quaternions):
            stream.write(f'{stamp//10**9}.{stamp%10**9:09d} '+
                         ' '.join(f'{v:.12f}' for v in [*pose[:3, 3], *quaternion])+'\n')


class RegistrationTest(unittest.TestCase):
    def setUp(self):
        self.reference = make_trajectory()
        self.rigid = SimilarityTransform(1., Rotation.from_euler('xyz', [.3, -.2, 1.1]).as_matrix(), np.array([2., -3., 1.]))

    def test_collinear_positions_resolve_rotation_with_camera_orientations(self):
        report = estimate_registration(self.reference, transformed(self.reference, self.rigid))
        self.assertTrue(report['accepted'], report['rejection_reasons'])
        fitted = SimilarityTransform.from_dict(report['transform'])
        np.testing.assert_allclose(fitted.rotation, self.rigid.rotation, atol=1e-7)
        np.testing.assert_allclose(fitted.translation, self.rigid.translation, atol=1e-7)
        self.assertEqual(fitted.scale, 1.)
        self.assertEqual(len(report['segments']), 4)
        self.assertTrue(all(item['heldout_position_m']['count'] for item in report['segments']))

    def test_sim3_inversion_keeps_orientation_proper_and_metric_default_rejects_scale(self):
        similarity = SimilarityTransform(1.7, self.rigid.rotation, self.rigid.translation)
        dense = transformed(self.reference, similarity)
        report = estimate_registration(self.reference, dense, similarity=True)
        self.assertTrue(report['accepted'])
        fitted = SimilarityTransform.from_dict(report['transform'])
        self.assertAlmostEqual(fitted.scale, 1.7, places=7)
        np.testing.assert_allclose(fitted.inverse_positions(dense.camera_to_world[:, :3, 3]),
                                   self.reference.camera_to_world[:, :3, 3], atol=1e-7)
        np.testing.assert_allclose(fitted.inverse_rotations(dense.camera_to_world[:, :3, :3]),
                                   self.reference.camera_to_world[:, :3, :3], atol=1e-7)
        np.testing.assert_allclose(fitted.inverse().transform_positions(dense.camera_to_world[:, :3, 3]),
                                   self.reference.camera_to_world[:, :3, 3], atol=1e-7)
        self.assertFalse(estimate_registration(self.reference, dense)['accepted'])

    def test_robust_fit_excludes_bad_training_pairs_without_using_heldout(self):
        dense = transformed(self.reference, self.rigid)
        poses = dense.camera_to_world.copy()
        # Only training exposures; held-out data remains untouched by fitting.
        bad = np.array([0, 10, 20, 30, 40, 50, 60, 70])
        poses[bad, :3, 3] += [2., -1., .8]
        poses[bad, :3, :3] = Rotation.from_euler('x', .5).as_matrix() @ poses[bad, :3, :3]
        report = estimate_registration(self.reference, Trajectory(dense.stamp_ns, poses))
        self.assertTrue(report['accepted'])
        self.assertEqual(report['training_inliers'], 72)
        self.assertLess(report['heldout_position_m']['max'], 1e-7)

    def unit_scaled_reports(self, poses):
        reports = []
        for unit_scale in (.3, 1., 3.):
            scaled = poses.copy()
            scaled[:, :3, 3] *= unit_scale
            report = estimate_registration(self.reference, Trajectory(self.reference.stamp_ns, scaled), similarity=True)
            reports.append(report)
        for report in reports:
            self.assertEqual(report['position_error_units'], 'reference_metres')
            self.assertEqual(report['accepted'], reports[1]['accepted'])
            self.assertEqual(report['rejection_reasons'], reports[1]['rejection_reasons'])
            self.assertEqual(report['training_inliers'], reports[1]['training_inliers'])
            for split in ('training_position_m', 'heldout_position_m'):
                for statistic in ('rmse', 'median', 'p95', 'max'):
                    self.assertAlmostEqual(report[split][statistic], reports[1][split][statistic], places=6)
            for segment, baseline in zip(report['segments'], reports[1]['segments']):
                np.testing.assert_allclose(segment['heldout_median_position_residual_vector_m'],
                    baseline['heldout_median_position_residual_vector_m'], atol=1e-6)
        for scale, report in zip((.3, 1., 3.), reports):
            self.assertAlmostEqual(report['transform']['scale']/scale, reports[1]['transform']['scale'], places=6)
        return reports

    def test_sim3_consensus_and_fit_are_invariant_to_dense_units_with_training_outliers(self):
        poses = transformed(self.reference, self.rigid).camera_to_world.copy()
        rng = np.random.default_rng(19)
        poses[:, :3, 3] += rng.normal(0, .012, (len(poses), 3))
        poses[:, :3, :3] = Rotation.from_rotvec(rng.normal(0, .002, (len(poses), 3))).as_matrix() @ poses[:, :3, :3]
        # Distinct translation and orientation outliers, all in the training set.
        poses[[0, 10, 20, 30], :3, 3] += [.8, -.5, .3]
        poses[[40, 50, 60, 70], :3, :3] = Rotation.from_euler('x', .3).as_matrix() @ poses[[40, 50, 60, 70], :3, :3]
        reports = self.unit_scaled_reports(poses)
        self.assertTrue(reports[0]['accepted'])
        self.assertEqual(reports[0]['training_inliers'], 72)
        # The scale cannot inflate to excuse outliers: the correct metric fit
        # remains within 1% despite separate bad translations/orientations.
        self.assertAlmostEqual(reports[1]['transform']['scale'], 1., delta=.01)

    def test_sim3_heldout_position_and_orientation_outliers_reject_at_every_dense_scale(self):
        poses = transformed(self.reference, self.rigid).camera_to_world.copy()
        poses[12, :3, 3] += [.4, 0, 0]
        poses[47, :3, :3] = Rotation.from_euler('x', .2).as_matrix() @ poses[47, :3, :3]
        reports = self.unit_scaled_reports(poses)
        self.assertFalse(reports[0]['accepted'])
        self.assertIn('heldout_position_max', reports[0]['rejection_reasons'])
        self.assertIn('heldout_orientation_max', reports[0]['rejection_reasons'])
        self.assertAlmostEqual(reports[0]['heldout_position_m']['max'], .4, places=6)

    def test_sim3_local_segment_bias_is_metric_and_rejects_at_every_dense_scale(self):
        poses = transformed(self.reference, self.rigid).camera_to_world.copy()
        indices = np.arange(len(poses))
        shifted = (indices >= 50) & (indices < 75) & (indices % 5 == 2)
        poses[shifted, :3, 3] += [.1, 0, 0]
        reports = self.unit_scaled_reports(poses)
        for report in reports:
            self.assertFalse(report['accepted'])
            self.assertEqual(report['rejection_reasons'], ['segment_2_nonuniform_drift'])
            self.assertAlmostEqual(report['segments'][2]['heldout_position_bias_m'], .1, places=6)

    def test_time_varying_drift_rejected_and_identity_requires_numeric_agreement(self):
        dense = transformed(self.reference, self.rigid)
        poses = dense.camera_to_world.copy()
        poses[:, 2, 3] += np.sin(np.linspace(0, 3*np.pi, len(poses)))*.45
        report = estimate_registration(self.reference, Trajectory(dense.stamp_ns, poses))
        self.assertFalse(report['accepted'])
        self.assertTrue(any('position' in reason or 'drift' in reason for reason in report['rejection_reasons']))
        self.assertTrue(estimate_registration(self.reference, self.reference, identity=True)['identity_verified'])
        with self.assertRaisesRegex(ValueError, 'identity registration'):
            estimate_registration(self.reference, dense, identity=True)

    def test_unobservable_scale_and_nonrigid_camera_rotations_rejected(self):
        poses = self.reference.camera_to_world.copy()
        poses[:, :3, 3] = 0
        stationary = Trajectory(self.reference.stamp_ns, poses)
        with self.assertRaisesRegex(ValueError, 'unobservable'):
            estimate_registration(stationary, transformed(stationary, self.rigid), similarity=True)
        poses[:, :3, :3] *= 2
        with self.assertRaises(ValueError):
            Trajectory(self.reference.stamp_ns, poses)

    def test_timestamp_matching_no_reuse_and_precise_tum_roundtrip(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/'poses.txt'
            write_tum(path, self.reference)
            loaded = load_tum(path)
            np.testing.assert_array_equal(loaded.stamp_ns, self.reference.stamp_ns)
            np.testing.assert_allclose(loaded.camera_to_world, self.reference.camera_to_world, atol=1e-11)
            shifted = Trajectory(loaded.stamp_ns+1000000, loaded.camera_to_world)
            pairs = match_poses(loaded, shifted, .002)
            self.assertEqual(len(pairs), 100)
            self.assertEqual(len(np.unique(pairs[:, 1])), 100)
            self.assertEqual(len(match_poses(loaded, shifted, .0001)), 0)

    def test_cli_hashes_inputs_without_changing_them_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            atlas, ply, poses, output = [root/name for name in ('Map.osa', 'dense.ply', 'poses.txt', 'Registration.json')]
            atlas.write_bytes(b'immutable descriptor atlas')
            ply.write_bytes(b'ply fixture; registration hashes geometry but does not edit it')
            write_tum(poses, self.reference)
            command = [sys.executable, str(Path(__file__).with_name('register_dense_reference.py')),
                '--reference-trajectory', str(poses), '--dense-trajectory', str(poses),
                '--atlas', str(atlas), '--dense-ply', str(ply), '--output', str(output), '--verify-identity']
            result = subprocess.run(command, capture_output=True, text=True,
                                    env=dict(os.environ, OPENBLAS_NUM_THREADS='1'))
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads(output.read_text())
            self.assertTrue(report['accepted'])
            self.assertEqual(len(report['atlas_sha256']), 64)
            self.assertEqual(report['inputs']['reference_trajectory']['sha256'], report['inputs']['dense_trajectory']['sha256'])
            self.assertEqual(atlas.read_bytes(), b'immutable descriptor atlas')
            second = subprocess.run(command, capture_output=True, text=True)
            self.assertNotEqual(second.returncode, 0)
            self.assertIn('immutable', second.stderr)


if __name__ == '__main__':
    unittest.main()
