"""Reject stale or partial dense artifacts at the sparse/dense handoff boundary."""
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class ReferenceHandoffTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.native, self.dense, self.data = [self.root/n for n in ('native', 'dense', 'data')]
        for p in (self.native, self.dense, self.data):
            p.mkdir()
        def write(path, value):
            path.write_text(json.dumps(value))
        self.write = write
        (self.native/'Map.osa').write_bytes(b'immutable descriptor-bearing atlas fixture')
        (self.native/'map_0_0_KeyFrameTrajectory.txt').write_text('1 0 0 0 0 0 0 1\n')
        (self.native/'map_0_0_sparse.pcd').write_text('sparse fixture')
        write(self.native/'Review.json', {'tracking_ok_fraction': 1.})
        write(self.native/'RunStatus.json', {'gaussian_trained': False})
        write(self.native/'NativeMaps.json', {'maps': [{'map_id': 0, 'init_kf_id': 0,
                    'keyframes': 4, 'points': 7, 'imu_initialized': True}]})
        for n in ('source_calibration.yaml', 'orbslam3.yaml'):
            (self.data/n).write_text('calibration fixture')
        write(self.data/'export_manifest.json', {'input': 'fixture',
              'settings_sha256': digest(self.data/'source_calibration.yaml')})
        (self.native/'InputManifest.json').write_bytes((self.data/'export_manifest.json').read_bytes())
        (self.root/'vocabulary').write_text('vocabulary fixture')
        for a, b in [('InputManifest.json', 'ORB_InputManifest.json'),
                     ('map_0_0_KeyFrameTrajectory.txt', 'InputKeyFrameTrajectory.txt')]:
            (self.dense/b).write_bytes((self.native/a).read_bytes())
        (self.dense/'point_cloud.ply').write_bytes(b'ply\nformat binary_little_endian 1.0\nelement vertex 2\nend_header\n')
        for n in ('config.yml', 'DatasetReview.json', 'FrameVerification.json', 'DepthStatus.json'):
            (self.dense/n).write_text('{}')
        self.status = {'mapper': 'DN-Splatter', 'gaussian_trained': True, 'input_keyframes': 4,
                       'gaussians': 2, 'pose_optimization': False,
                       'config_path': str(self.dense/'config.yml'), 'dataset': str(self.dense)}
        self.review = {'pose_frame_consistent': True, 'resources': {'exit_code': 0, 'budget_exceeded': None},
                       'gaussians': 2, 'model': {'sha256': digest(self.dense/'point_cloud.ply')},
                       'frame_verification': {'atlas_sha256': digest(self.native/'Map.osa'),
                            'world_scale': 1., 'max_camera_matrix_difference': 1e-7,
                            'post_training_checked': True,
                            'trajectory_sha256': digest(self.native/'map_0_0_KeyFrameTrajectory.txt')}}

    def tearDown(self):
        self.temporary.cleanup()

    def package(self):
        self.write(self.dense/'RunStatus.json', self.status)
        self.write(self.dense/'Review.json', self.review)
        command=[sys.executable, str(Path(__file__).resolve().parents[1]/'package_reference.py'),
            str(self.native), '--dense-run', str(self.dense), '--dataset', str(self.data),
            '--vocabulary', str(self.root/'vocabulary'), '--output', str(self.root/'bundle')]
        if hasattr(self,'registration'):
            command += ['--registration',str(self.registration),'--scene-id','indoor_lab']
        return subprocess.run(command,capture_output=True,text=True)

    def registered_fixture(self):
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
        from registration import estimate_registration,load_tum
        reference=self.native/'map_0_0_KeyFrameTrajectory.txt'
        dense_poses=self.dense/'OptimizedKeyFrameTrajectory.txt'
        reference_rows,dense_rows=[],[]
        angle=.4
        for i in range(30):
            x=i*.1
            reference_rows.append(f'{i+1} {x} 0 0 0 0 0 1\n')
            dense_rows.append(f'{i+1} {1.25*math.cos(angle)*x+3} {1.25*math.sin(angle)*x-2} 1 0 0 {math.sin(angle/2)} {math.cos(angle/2)}\n')
        reference.write_text(''.join(reference_rows))
        (self.dense/'InputKeyFrameTrajectory.txt').write_bytes(reference.read_bytes())
        dense_poses.write_text(''.join(dense_rows))
        maps=json.loads((self.native/'NativeMaps.json').read_text())
        maps['maps'][0]['keyframes']=30
        self.write(self.native/'NativeMaps.json',maps)
        self.status.update(input_keyframes=30,pose_optimization=True)
        self.review['pose_frame_consistent']=False
        self.review['frame_verification'].update(world_scale=1.25,max_camera_matrix_difference=.5,
            trajectory_sha256=digest(reference),dense_trajectory_sha256=digest(dense_poses))
        report=estimate_registration(load_tum(reference),load_tum(dense_poses),similarity=True)
        inputs={'atlas':self.native/'Map.osa','reference_trajectory':reference,
                'dense_trajectory':dense_poses,'dense_ply':self.dense/'point_cloud.ply'}
        report['inputs']={name:{'path':str(path),'sha256':digest(path)} for name,path in inputs.items()}
        report['atlas_sha256']=digest(inputs['atlas'])
        report['dense_ply_sha256']=digest(inputs['dense_ply'])
        self.registration=self.root/'Registration.json'
        self.write(self.registration,report)
        return report

    def constrained_fixture(self):
        self.status.update(profile='constrained',constraints_passed=True)
        self.write(self.dense/'ConstraintCheck.json',{'passed':True,'scales_finite':True,'gaussians':2})
        self.write(self.dense/'TrainingSettings.json',{'arguments':{'profile':'constrained','min_sigma':.002,
            'max_sigma':.05,'max_aspect':4.,'gaussian_target':1000}})
        self.review['model']['shape']={'count':2,'sigma_min_m':.003,'sigma_max_m':.04,'aspect_max':3.9}

    def test_completed_map_keeps_native_atlas_identity(self):
        result = self.package()
        self.assertEqual(result.returncode, 0, result.stderr)
        manifest = json.loads((self.root/'bundle/reference_bundle.json').read_text())
        self.assertEqual(manifest['bundle_id'], digest(self.native/'Map.osa'))
        self.assertEqual(manifest['mapper'], 'DN-Splatter')
        self.assertFalse(manifest['georeferenced'])
        self.assertEqual(digest(self.root/'bundle/atlas/Map.osa'), digest(self.native/'Map.osa'))

    def test_mismatched_export_or_modified_onboard_calibration_rejected(self):
        manifest = self.data/'export_manifest.json'
        original = manifest.read_bytes()
        manifest.write_text('{"input":"another recording"}')
        result = self.package()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('differs from the native reference export', result.stderr)
        self.assertFalse((self.root/'bundle').exists())
        manifest.write_bytes(original)
        (self.data/'source_calibration.yaml').write_text('old gyro conversion calibration')
        result = self.package()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('Source calibration changed', result.stderr)
        self.assertFalse((self.root/'bundle').exists())

    def test_corrected_calibration_evidence_is_verified_and_installed(self):
        report = self.data/'calibration_data.json'
        report.write_text('{"completed_fit":true}')
        manifest = json.loads((self.data/'export_manifest.json').read_text())
        update = {'candidate_calibration_sha256': manifest['settings_sha256'],
                  'calibration_report_sha256': digest(report)}
        manifest['calibration_update'] = update
        self.write(self.data/'CalibrationUpdate.json', update)
        for path in (self.data/'export_manifest.json', self.native/'InputManifest.json',
                     self.dense/'ORB_InputManifest.json'):
            self.write(path, manifest)
        original = report.read_bytes()
        report.write_text('{"completed_fit":false}')
        self.assertNotEqual(self.package().returncode, 0)
        self.assertFalse((self.root/'bundle').exists())
        report.write_bytes(original)
        result = self.package()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual((self.root/'bundle/calibration/calibration_data.json').read_bytes(), original)

    def test_valid_independent_registration_allows_optimized_dense_camera_poses(self):
        self.registered_fixture()
        result=self.package()
        self.assertEqual(result.returncode,0,result.stderr)
        manifest=json.loads((self.root/'bundle/reference_bundle.json').read_text())
        self.assertEqual(manifest['version'],3)
        self.assertEqual(manifest['representation'],'gaussian_splats')
        self.assertEqual(manifest['scene_id'],'indoor_lab')
        self.assertEqual(manifest['registration'],'registration/reference_to_dense.json')
        self.assertEqual(digest(self.root/'bundle/poses/keyframes.txt'),digest(self.native/'map_0_0_KeyFrameTrajectory.txt'))
        self.assertEqual(digest(self.root/'bundle/poses/dense_keyframes.txt'),digest(self.dense/'OptimizedKeyFrameTrajectory.txt'))
        self.assertNotEqual(digest(self.root/'bundle/poses/keyframes.txt'),digest(self.root/'bundle/poses/dense_keyframes.txt'))
        self.assertEqual(digest(self.root/'bundle/atlas/Map.osa'),digest(self.native/'Map.osa'))

    def test_registration_rejects_every_wrong_bound_input_hash(self):
        report=self.registered_fixture()
        for name in ('atlas','reference_trajectory','dense_trajectory','dense_ply'):
            with self.subTest(name=name):
                edited=json.loads(json.dumps(report))
                edited['inputs'][name]['sha256']='0'*64
                self.write(self.registration,edited)
                self.assertNotEqual(self.package().returncode,0)
                self.assertFalse((self.root/'bundle').exists())

    def test_unaccepted_registration_and_unreviewed_dense_poses_rejected(self):
        report=self.registered_fixture()
        for accepted in (False, 'false', 1):
            with self.subTest(accepted=accepted):
                report['accepted']=accepted
                self.write(self.registration,report)
                self.assertNotEqual(self.package().returncode,0)
        report['accepted']=True
        self.write(self.registration,report)
        del self.review['frame_verification']['dense_trajectory_sha256']
        self.assertNotEqual(self.package().returncode,0)
        self.assertFalse((self.root/'bundle').exists())

    def test_reversed_direction_label_rejected(self):
        report=self.registered_fixture()
        report['transform']['direction']='p_reference = scale * R * p_dense + t'
        self.write(self.registration,report)
        self.assertNotEqual(self.package().returncode,0)
        self.assertFalse((self.root/'bundle').exists())

    def test_forged_acceptance_cannot_hide_a_heldout_pose_outlier(self):
        report=self.registered_fixture()
        trajectory=self.dense/'OptimizedKeyFrameTrajectory.txt'
        rows=trajectory.read_text().splitlines()
        fields=rows[12].split()  # Index 12 belongs to the independent holdout.
        fields[1]=str(float(fields[1])+1.)
        rows[12]=' '.join(fields)
        trajectory.write_text('\n'.join(rows)+'\n')
        # Even a report updated to match the new bytes cannot claim that this
        # incorrect pose passed a previously good registration's validation.
        report['inputs']['dense_trajectory']['sha256']=digest(trajectory)
        self.review['frame_verification']['dense_trajectory_sha256']=digest(trajectory)
        self.write(self.registration,report)
        result=self.package()
        self.assertNotEqual(result.returncode,0)
        self.assertIn('held-out validation',result.stderr)
        self.assertFalse((self.root/'bundle').exists())

    def test_swapped_registration_transform_rejected_even_if_claimed_accepted(self):
        report=self.registered_fixture()
        from registration import SimilarityTransform
        report['transform']=SimilarityTransform.from_dict(report['transform']).inverse().as_dict()
        self.write(self.registration,report)
        result=self.package()
        self.assertNotEqual(result.returncode,0)
        self.assertIn('Registration transform',result.stderr)
        self.assertFalse((self.root/'bundle').exists())

    def test_constrained_packaging_checks_independent_ply_shape_and_copies_settings(self):
        self.constrained_fixture()
        for field,value in [('sigma_max_m',.08),('aspect_max',5.),('sigma_min_m',.0001),('sigma_max_m',float('nan'))]:
            with self.subTest(field=field,value=value):
                original=self.review['model']['shape'][field]
                self.review['model']['shape'][field]=value
                result=self.package()
                self.assertNotEqual(result.returncode,0)
                self.assertFalse((self.root/'bundle').exists())
                self.review['model']['shape'][field]=original
        result=self.package()
        self.assertEqual(result.returncode,0,result.stderr)
        manifest=json.loads((self.root/'bundle/reference_bundle.json').read_text())
        self.assertTrue(manifest['gaussian_constraints']['independent_ply_shape_checked'])
        self.assertIn('reports/ConstraintCheck.json',manifest['artifacts'])
        self.assertIn('reports/TrainingSettings.json',manifest['artifacts'])

    def test_subset_cannot_replace_full_reference(self):
        self.status['input_keyframes'] = 3
        self.assertNotEqual(self.package().returncode, 0)
        self.assertFalse((self.root/'bundle').exists())

    def test_mcmc_requires_the_same_frozen_pose_and_atlas_checks(self):
        self.status['mapper'] = 'gsplat-MCMC'
        self.review['frame_verification']['world_scale'] = .5
        self.assertNotEqual(self.package().returncode, 0)
        self.review['frame_verification']['world_scale'] = 1.
        result = self.package()
        self.assertEqual(result.returncode, 0, result.stderr)
        manifest = json.loads((self.root/'bundle/reference_bundle.json').read_text())
        self.assertEqual(manifest['mapper'], 'gsplat-MCMC')

    def test_legacy_diskchungs_status_remains_supported(self):
        self.status = {'mapper': 'DiskChunGS', 'input_keyframes': 4, 'gaussian_iterations': 32}
        (self.dense/'GaussianConfig.yaml').write_text('legacy fixture')
        (self.dense/'training_metrics.csv').write_text('iteration\n32\n')
        result = self.package()
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_recentered_camera_or_updated_ply_requires_new_review(self):
        self.review['frame_verification']['max_camera_matrix_difference'] = .01
        self.assertNotEqual(self.package().returncode, 0)
        self.review['frame_verification']['max_camera_matrix_difference'] = 1e-7
        with (self.dense/'point_cloud.ply').open('ab') as stream:
            stream.write(b'changed since renderer review')
        self.assertNotEqual(self.package().returncode, 0)
        self.assertFalse((self.root/'bundle').exists())

    def test_different_trajectory_cannot_share_atlas(self):
        (self.dense/'InputKeyFrameTrajectory.txt').write_text('1 3 0 0 0 0 0 1\n')
        self.assertNotEqual(self.package().returncode, 0)
        self.assertFalse((self.root/'bundle').exists())

    def test_sparse_install_uses_verified_atlas_and_skips_gaussians(self):
        result = self.package()
        self.assertEqual(result.returncode, 0, result.stderr)
        (self.root/'bundle/atlas/Map.osa').unlink()
        (self.root/'bundle/gaussian/point_cloud.ply').unlink()
        script = Path(__file__).resolve().parents[1]/'install_reference.py'
        command = [sys.executable, str(script), str(self.root/'bundle'), '--output', str(self.root/'installed'),
                   '--vocabulary', str(self.root/'vocabulary'), '--atlas-from', str(self.native/'Map.osa')]
        installed = subprocess.run(command, capture_output=True, text=True)
        self.assertEqual(installed.returncode, 0, installed.stderr)
        self.assertFalse((self.root/'installed/gaussian').exists())
        self.assertEqual(digest(self.root/'installed/atlas/Map.osa'), digest(self.native/'Map.osa'))
        report = json.loads((self.root/'installed/OnboardInstallation.json').read_text())
        self.assertTrue(report['vocabulary_sha256_verified'])
        self.assertFalse(report['runtime_started'])
        self.assertFalse(report['live_localization_validated'])

    def test_wrong_vocabulary_prevents_sparse_install(self):
        result = self.package()
        self.assertEqual(result.returncode, 0, result.stderr)
        (self.root/'vocabulary').write_text('different vocabulary')
        script = Path(__file__).resolve().parents[1]/'install_reference.py'
        installed = subprocess.run([sys.executable, str(script), str(self.root/'bundle'),
            '--output', str(self.root/'installed'), '--vocabulary', str(self.root/'vocabulary')], capture_output=True)
        self.assertNotEqual(installed.returncode, 0)
        self.assertFalse((self.root/'installed').exists())

    def test_sparse_install_skips_dense_color_cloud_assets(self):
        self.assertEqual(self.package().returncode, 0)
        root = self.root/'bundle'
        manifest = json.loads((root/'reference_bundle.json').read_text())
        manifest['representation'] = 'colored_point_cloud'
        # A sparse install does not require the large dense asset to be copied.
        manifest['artifacts']['dense/point_cloud.ply'] = dict(sha256='not-transferred', bytes=100000000)
        (root/'reference_bundle.json').write_text(json.dumps(manifest))
        installed = subprocess.run([sys.executable, str(Path(__file__).resolve().parents[1]/'install_reference.py'),
            str(root), '--output', str(self.root/'installed'), '--vocabulary', str(self.root/'vocabulary')], capture_output=True)
        self.assertEqual(installed.returncode, 0, installed.stderr)
        self.assertFalse((self.root/'installed/dense').exists())


if __name__ == '__main__':
    unittest.main()
