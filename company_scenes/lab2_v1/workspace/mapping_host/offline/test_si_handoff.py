"""CPU contract checks for operator bag -> frozen SI -> reviewed dense -> live bundle.

Synthetic atlas/model fixtures exercise formats and gates only. They never
claim to validate native atlas deserialization, GPU training or physical accuracy.
"""
import argparse
import contextlib
import csv
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'mapping_host/offline'))
from import_si_reference import import_reference, inspect_inputs
from prepare_dataset import select
from infer_depth import _export_lineage, _visual_camera
from tools.decxin_dense_map import calibration, digest, load_trajectory
from tools.finish_company_reconstruction import finish
from tools.demo_scene import register
from mapping_host.mission.scenes import load_catalog, validate_scene


def write(path, value):
    path.write_text(json.dumps(value, indent=2)+'\n')


class SIHandoffTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.run, self.export, self.reference = [self.root/n for n in ('si', 'export', 'reference')]
        self.run.mkdir(); self.export.mkdir()
        # Small genuine OpenCV calibration/rectification with nonzero time shift.
        settings = self.run/'settings.yaml'
        fs = cv2.FileStorage(str(settings), cv2.FILE_STORAGE_WRITE)
        fs.write('Camera_width', 32); fs.write('Camera_height', 24)
        fs.write('Camera_bf', 1.8); fs.write('Camera_timeshift', .008)
        K = np.array([[30., 0., 16.], [0., 30., 12.], [0., 0., 1.]])
        for side in ('LEFT', 'RIGHT'):
            fs.write(side+'_K', K); fs.write(side+'_D', np.zeros((1,5)))
            fs.write(side+'_R', np.eye(3)); P = np.column_stack([K, np.zeros(3)])
            if side == 'RIGHT': P[0,3] = -1.8
            fs.write(side+'_P', P)
        fs.release()
        settings.write_text(settings.read_text().replace('Camera_', 'Camera.').replace('LEFT_', 'LEFT.').replace('RIGHT_', 'RIGHT.'))
        camera, _, _ = calibration(settings)
        self.origin = 1700000000008000000
        trajectory = self.run/'map_0_0_visual_KeyFrameTrajectory.txt'
        # Optical +Z looks along native +Y, native +Z is gravity up.
        trajectory.write_text(''.join(f'17000000{i:02d}.008000000 {i*.1:.4f} 0 1 -0.7071067811865476 0 0 0.7071067811865476\n'
                                      for i in range(24)))
        shutil.copy2(trajectory, self.run/'map_0_0_visual_CameraTrajectory.txt')
        (self.run/'Map_visual.osa').write_bytes(b'Synthetic test atlas, never deserialized')
        (self.run/'map_0_0_visual.pcd').write_text('FIELDS x y z\nPOINTS 2\nDATA ascii\n0 0 1\n1 0 1\n')
        write(self.run/'Alignment.json', dict(tracking_mode='stereo_inertial', maps=[dict(
            map_id=0, init_kf_id=0, gravity_aligned=True, prior_aided=False, rotation_map_visual=np.eye(3).flatten().tolist())]))
        (self.run/'TrackingHealth.csv').write_text('timestamp,state,map_id,init_kf_id\n'+
            ''.join(f'{i},2,0,0\n' for i in range(24)))
        stamps, poses = load_trajectory(trajectory)
        for side in ('left', 'right'):
            (self.export/side).mkdir()
            for stamp in stamps:
                cv2.imwrite(str(self.export/side/(str(int(stamp)-8000000)+'.png')), np.full((24,32,3), 90, np.uint8))
        self.manifest = dict(version=1, frame_id='visual_map_0_0', camera=camera,
            pose_convention='T_world_rectified_left_optical', trajectory_clock='shifted',
            bag='/received/new_scene', bag_report=dict(bag='/received/new_scene'),
            recording_first_covered_exposure_shifted_ns=self.origin,
            settings_sha256=digest(settings), trajectory_sha256=digest(trajectory), atlas_sha256=digest(self.run/'Map_visual.osa'),
            frames=[dict(key=str(int(stamp)-8000000), raw_stamp_ns=int(stamp)-8000000,
                         trajectory_stamp_ns=int(stamp), T_world_camera=pose.tolist()) for stamp,pose in zip(stamps,poses)])
        write(self.export/'manifest.json', self.manifest)
        self.vocabulary = self.root/'ORBvoc.txt'; self.vocabulary.write_text('Synthetic test vocabulary')
        write(self.run/'SI_RuntimeIdentity.json', dict(vocabulary_sha256=digest(self.vocabulary),
            executable_sha256='0'*64, settings_sha256=digest(settings)))

    def imported(self):
        return import_reference(self.run, self.export, self.reference)

    def trained_fixture(self):
        """Stand in for already-completed training; no training is performed."""
        self.imported()
        self.dense = self.root/'experiment/model'; self.dense.mkdir(parents=True)
        native = self.reference/'native'
        for source, target in [('InputManifest.json', 'ORB_InputManifest.json'),
                               ('map_0_0_KeyFrameTrajectory.txt', 'InputKeyFrameTrajectory.txt')]:
            shutil.copy2(native/source, self.dense/target)
        names = ['x','y','z','f_dc_0','f_dc_1','f_dc_2','opacity','scale_0','scale_1','scale_2','rot_0','rot_1','rot_2','rot_3']
        values = np.zeros(2, dtype=[(name,'<f4') for name in names]); values['rot_0'] = 1.
        for name in ('scale_0','scale_1','scale_2'): values[name] = -4.
        (self.dense/'point_cloud.ply').write_bytes(('ply\nformat binary_little_endian 1.0\nelement vertex 2\n'+
            ''.join('property float '+name+'\n' for name in names)+'end_header\n').encode()+values.tobytes())
        verification = dict(atlas_sha256=digest(native/'Map.osa'), world_scale=1., max_camera_matrix_difference=0.,
            post_training_checked=True, trajectory_sha256=digest(native/'map_0_0_KeyFrameTrajectory.txt'))
        for name in ('config.yml', 'DatasetReview.json', 'DepthStatus.json'):
            (self.dense/name).write_text('{}')
        write(self.dense/'FrameVerification.json', verification)
        write(self.dense/'RunStatus.json', dict(mapper='DN-Splatter', gaussian_trained=True, input_keyframes=24,
            gaussians=2, pose_optimization=False, config_path=str(self.dense/'config.yml'), dataset=str(self.dense)))
        write(self.dense/'Review.json', dict(pose_frame_consistent=True,
            resources=dict(exit_code=0, budget_exceeded=None), gaussians=2,
            model=dict(sha256=digest(self.dense/'point_cloud.ply')), frame_verification=verification))

    def test_import_preserves_native_identity_and_real_gpu_selection_contract(self):
        result = self.imported()
        self.assertEqual(result['keyframes'], 24)
        native, dataset = self.reference/'native', self.reference/'dataset'
        for a,b in [('Map_visual.osa','Map.osa'), ('map_0_0_visual_KeyFrameTrajectory.txt','map_0_0_KeyFrameTrajectory.txt'),
                    ('map_0_0_visual_CameraTrajectory.txt','map_0_0_CameraTrajectory.txt')]:
            self.assertEqual(digest(self.run/a), digest(native/b))
        self.assertEqual(digest(self.run/'settings.yaml'), digest(dataset/'source_calibration.yaml'))
        self.assertEqual(digest(native/'InputManifest.json'), digest(dataset/'export_manifest.json'))
        with contextlib.redirect_stdout(io.StringIO()):
            select(argparse.Namespace(dataset=dataset, native_run=native, output=self.root/'gpu',
                start_seconds=0., end_seconds=float('inf'), max_keyframes=None))
        selection = json.loads((self.root/'gpu/selection.json').read_text())
        self.assertEqual(selection['selected_keyframes'], 24)
        _export_lineage(dataset, selection['input_manifest_sha256'])
        _visual_camera(self.root/'gpu', selection)
        with (dataset/'stereo.csv').open() as stream:
            for row in csv.DictReader(stream):
                self.assertEqual(int(row['stamp_ns'])-int(row['raw_stamp_ns']),8000000)
        np.testing.assert_allclose(selection['frames'][0]['Twc_cv'],self.manifest['frames'][0]['T_world_camera'])
        with self.assertRaisesRegex(ValueError,'new output'):
            self.imported()

    def test_wrong_pose_time_calibration_frame_or_partial_keyframes_are_rejected(self):
        original = json.loads(json.dumps(self.manifest))
        mutations = [lambda m:m.update(settings_sha256='0'*64), lambda m:m.update(atlas_sha256='0'*64),
            lambda m:m.update(frame_id='visual_map_1_0'), lambda m:m.update(trajectory_clock='raw'),
            lambda m:m['frames'][0].update(raw_stamp_ns=m['frames'][0]['raw_stamp_ns']+8000000),
            lambda m:m['frames'][0]['T_world_camera'][0].__setitem__(3, 99.), lambda m:m['frames'].pop()]
        for mutation in mutations:
            with self.subTest(mutation=mutation):
                value = json.loads(json.dumps(original)); mutation(value)
                write(self.export/'manifest.json',value)
                with self.assertRaises(ValueError): self.imported()
                self.assertFalse(self.reference.exists())

    def test_initialization_and_fragmented_map_selection_gate(self):
        path = self.run/'Alignment.json'; value = json.loads(path.read_text())
        value['maps'][0]['gravity_aligned'] = False; write(path,value)
        with self.assertRaisesRegex(ValueError,'initialization'): self.imported()
        value['maps'][0]['gravity_aligned'] = True
        value['maps'].append(dict(value['maps'][0],map_id=7,init_kf_id=100)); write(path,value)
        with self.assertRaisesRegex(ValueError,'Fragmented'): self.imported()
        self.assertEqual(inspect_inputs(self.run,self.export,0,0)['source_map_count'],2)

    def test_finished_bundle_passes_unchanged_registration_and_live_validator_without_bag(self):
        self.trained_fixture()
        output = self.root/'company/maps/company_new_scene_v1'
        with contextlib.redirect_stdout(io.StringIO()):
            finished = finish(self.reference,self.dense,self.vocabulary,output,'new_scene',0.,23.)
        self.assertTrue(finished['live_scene_validation_passed'])
        self.assertEqual(digest(output/'atlas/Map.osa'),digest(self.run/'Map_visual.osa'))
        self.assertEqual(digest(output/'poses/camera_trajectory.txt'),digest(self.run/'map_0_0_visual_CameraTrajectory.txt'))
        self.assertTrue((output/'reports/SIImport.json').is_file())
        catalog = self.root/'company/maps/demo_scenes.json'
        write(catalog,dict(version=1,scenes={}))
        entry = dict(label='New scene',bundle='maps/company_new_scene_v1', live_only=True,
            mission_port=8091, output_namespace='/decxin/new_scene/reference', imu_conversion='recorded',max_fps=7.)
        with patch('tools.demo_scene.ensure_stopped'):
            register(self.root/'company',catalog,'new_scene',entry,vocabulary=self.vocabulary)
        loaded = load_catalog(catalog,self.root/'company')['new_scene']
        self.assertTrue(validate_scene(loaded,self.root/'company',self.vocabulary,require_recording=False))
        checksums = (output/'SHA256SUMS').read_text().splitlines()
        for line in checksums:
            expected, name = line.split('  ',1)
            self.assertEqual(digest(output/name),expected)

    def test_finish_fails_atomically_for_incomplete_review_or_bad_route(self):
        self.trained_fixture()
        output = self.root/'maps/rejected'
        # A vertical-only camera segment or a trim without poses must not
        # produce a directory that looks ready for company registration.
        with self.assertRaises(ValueError):
            with contextlib.redirect_stdout(io.StringIO()):
                finish(self.reference,self.dense,self.vocabulary,output,'new_scene',50.,60.)
        self.assertFalse(output.exists())
        path = self.dense/'Review.json'; review = json.loads(path.read_text())
        review['pose_frame_consistent'] = False; write(path,review)
        with self.assertRaisesRegex(ValueError,'fixed SI poses'):
            finish(self.reference,self.dense,self.vocabulary,output,'new_scene',0.,23.)
        self.assertFalse(output.exists())

    def test_finish_rejects_a_vocabulary_different_from_si_creation(self):
        self.trained_fixture()
        wrong = self.root/'wrong-vocabulary.txt'; wrong.write_text('Different vocabulary')
        output = self.root/'maps/rejected'
        with self.assertRaisesRegex(ValueError,'Vocabulary differs'):
            finish(self.reference,self.dense,wrong,output,'new_scene',0.,23.)
        self.assertFalse(output.exists())


if __name__ == '__main__':
    unittest.main()
