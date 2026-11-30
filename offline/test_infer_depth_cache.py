"""Cached reconstruction must work without a GPU or an installed torch package."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

import numpy as np
import cv2


class CachedDepthTest(unittest.TestCase):
    def test_gyro_only_correction_preserves_depth_provenance(self):
        from infer_depth import same_exposure_export
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            old, new = root/'old', root/'new'
            old.mkdir(); new.mkdir()
            original = {'bag': 'recording', 'camera': {'baseline_m': .065}, 'imu_samples': 10}
            path = old/'export_manifest.json'
            path.write_text(json.dumps(original))
            old_hash = hashlib.sha256(path.read_bytes()).hexdigest()
            corrected = dict(original, imu_correction={
                'source_manifest_sha256': old_hash, 'timestamps_changed': False})
            new_path = new/'export_manifest.json'
            def check():
                new_path.write_text(json.dumps(corrected))
                return same_exposure_export(
                    {'dataset': str(new), 'input_manifest_sha256': hashlib.sha256(new_path.read_bytes()).hexdigest()},
                    {'dataset': str(old), 'input_manifest_sha256': old_hash})
            self.assertTrue(check())
            corrected['camera'] = {'baseline_m': .07}
            self.assertFalse(check())
            corrected['camera'] = original['camera']
            corrected['imu_correction']['timestamps_changed'] = True
            self.assertFalse(check())
            corrected['imu_correction']['timestamps_changed'] = False
            path.write_text(json.dumps(dict(original, bag='replaced recording')))
            self.assertFalse(check())

    def test_cached_only_does_not_import_torch_and_requires_every_exposure(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = root/'dataset'
            (dataset/'raw_depth').mkdir(parents=True)
            checkpoint = root/'verified-checkpoint'
            checkpoint.write_bytes(b'cached-only fixture does not deserialize a model')
            (root/'torch.py').write_text('raise RuntimeError("GPU framework must not load for cached-only validation")\n')
            (dataset/'selection.json').write_text(json.dumps({'height': 24, 'width': 32,
                'frames': [{'id': '000000'}]}))
            for side in ('left', 'right'):
                np.save(dataset/'raw_depth'/f'000000_{side}.npy', np.ones((24, 32), np.float32))
            command = [sys.executable, str(Path(__file__).with_name('infer_depth.py')), str(dataset),
                '--repo', str(root/'unused-repository'), '--checkpoint', str(checkpoint),
                '--expected-sha256', hashlib.sha256(checkpoint.read_bytes()).hexdigest(), '--cached-only']
            environment = dict(os.environ, PYTHONPATH=str(root), OPENBLAS_NUM_THREADS='1')
            result = subprocess.run(command, env=environment, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue(json.loads((dataset/'DepthStatus.json').read_text())['cached_only'])
            (dataset/'DepthStatus.json').unlink()
            (dataset/'raw_depth/000000_right.npy').unlink()
            result = subprocess.run(command, env=environment, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('Cached-only depth missing exposure', result.stderr)
            self.assertFalse((dataset/'DepthStatus.json').exists())


class CalibratedImageReuseTest(unittest.TestCase):
    def setUp(self):
        from infer_depth import reuse_calibrated_images
        from prepare_dataset import sha256, save_json
        self.reuse, self.sha, self.save = reuse_calibrated_images, sha256, save_json
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.old_export, self.new_export, self.old, self.new = [self.root/n for n in ('old_export', 'new_export', 'old_depth', 'new_depth')]
        for p in (self.old_export, self.new_export, self.old, self.new):
            p.mkdir()
        for p in (self.old, self.new):
            (p/'raw_depth').mkdir()
        self.checkpoint = self.root/'weights.pth'
        self.checkpoint.write_bytes(b'verified model fixture')
        (self.root/'cfg.yaml').write_text('vit_size: vitl\n')
        self.K = [[8., 0., 4.], [0., 8., 3.], [0., 0., 1.]]
        self.visual = dict(K=self.K, width=8, height=6, baseline_m=.06)
        for side in ('left', 'right'):
            (self.old_export/side).mkdir()
            cv2.imwrite(str(self.old_export/side/'100.png'), np.full((6, 8, 3), 90, np.uint8))
        self.old_manifest = self.make_export(self.old_export, .009, 0)
        self.old_selection = self.make_selection(self.old_export, self.old, self.old_manifest, 1009000000)
        self.settings = dict(selection_sha256='', checkpoint_sha256=self.sha(self.checkpoint),
            iterations=24, near_m=.25, far_m=10., model='FoundationStereo ViT-L', left_right_check=True)
        old_settings = dict(self.settings, selection_sha256=self.sha(self.old/'selection.json'))
        # Some filesystems update ctime only once per scheduler tick. Keep
        # source creation strictly before inference, as real legacy caches are.
        time.sleep(.03)
        for side in ('left', 'right'):
            np.save(self.old/'raw_depth'/('000000_'+side+'.npy'), np.ones((6, 8), np.float32))
        self.save(self.old/'DepthInput.json', old_settings)
        self.save(self.old/'DepthStatus.json', dict(old_settings, frames=[dict(id='000000')]))
        for side in ('left', 'right'):
            (self.new_export/side).symlink_to(self.old_export/side, target_is_directory=True)
        self.new_manifest = self.make_export(self.new_export, .008020679, 1)
        self.new_manifest['calibration_update'] = dict(source_export=str(self.old_export),
            source_manifest_sha256=self.sha(self.old_export/'export_manifest.json'),
            source_files_sha256={name: self.sha(self.old_export/name) for name in
                ('imu.csv', 'stereo.csv', 'source_calibration.yaml', 'orbslam3.yaml')},
            images_changed=False, stereo_stamp_delta_ns=-979321)
        self.save(self.new_export/'export_manifest.json', self.new_manifest)
        self.new_selection = self.make_selection(self.new_export, self.new, self.new_manifest, 1008020679)
        self.settings['selection_sha256'] = self.sha(self.new/'selection.json')
        time.sleep(.03)

    def tearDown(self):
        self.temp.cleanup()

    def make_export(self, directory, shift, extrinsic):
        (directory/'source_calibration.yaml').write_text(f'Camera.timeshift: {shift}\nIMU.Tbc: {extrinsic}\n')
        (directory/'orbslam3.yaml').write_text('%YAML:1.0\n---\nCamera.type: "Rectified"\nCamera1.fx: 8.\nCamera1.fy: 8.\nCamera1.cx: 4.\nCamera1.cy: 3.\nCamera.width: 8\nCamera.height: 6\nStereo.b: 0.06\nIMU.Tbc.fixture: '+str(extrinsic)+'\n')
        (directory/'imu.csv').write_text('timestamp,gyro\n1,0\n')
        stamp = 1000000000+round(shift*1e9)
        (directory/'stereo.csv').write_text(f'stamp_ns,left,right,raw_stamp_ns\n{stamp},left/100.png,right/100.png,1000000000\n')
        manifest = dict(bag='/same/recording', camera=dict(self.visual, camera_timeshift_s=shift),
                        image_encoding='rectified BGR PNG', settings_sha256=self.sha(directory/'source_calibration.yaml'))
        self.save(directory/'export_manifest.json', manifest)
        return manifest

    def make_selection(self, export, output, manifest, stamp):
        (output/'camera.yaml').write_bytes((export/'orbslam3.yaml').read_bytes())
        selection = dict(self.visual, dataset=str(export),
            calibration_sha256=self.sha(export/'orbslam3.yaml'), input_manifest_sha256=self.sha(export/'export_manifest.json'),
            atlas_sha256='new-atlas', trajectory_sha256='new-poses',
            frames=[dict(id='000000', stamp_ns=stamp, left=str(export/'left/100.png'),
                         right=str(export/'right/100.png'), Twc_cv=np.eye(4).tolist())])
        self.save(output/'selection.json', selection)
        return selection

    def call(self):
        return self.reuse(self.new, self.old, self.settings, self.checkpoint)

    def refresh_new(self):
        self.save(self.new_export/'export_manifest.json', self.new_manifest)
        self.new_selection['input_manifest_sha256'] = self.sha(self.new_export/'export_manifest.json')
        self.save(self.new/'selection.json', self.new_selection)
        self.settings['selection_sha256'] = self.sha(self.new/'selection.json')

    def test_accepts_imu_only_calibration_and_shifted_timestamps_by_exact_pair(self):
        report = self.call()
        self.assertEqual(report['matched_pairs'], 1)
        self.assertEqual(report['frames'][0]['corrected_stamp_ns']-report['frames'][0]['source_corrected_stamp_ns'], -979321)
        self.assertFalse(report['frames'][0]['historical_image_hash_available'])
        self.assertEqual(report['frames'][0]['image_sha256'][0], self.sha(self.old_export/'left/100.png'))
        self.assertEqual((self.new/'raw_depth/000000_left.npy').stat().st_ino,
                         (self.old/'raw_depth/000000_left.npy').stat().st_ino)
        self.assertFalse((self.new/'DepthStatus.json').exists())

    def test_rejects_changed_pixels_even_if_mtime_is_restored(self):
        image = self.old_export/'left/100.png'; before = image.stat()
        cv2.imwrite(str(image), np.full((6, 8, 3), 91, np.uint8))
        os.utime(image, ns=(before.st_atime_ns, before.st_mtime_ns))
        with self.assertRaisesRegex(ValueError, 'source image changed'):
            self.call()
        self.assertFalse(list((self.new/'raw_depth').iterdir()))

    def test_rejects_visual_calibration_changes_and_forged_selection(self):
        for field, value in (('baseline_m', .07), ('K', [[9., 0., 4.], [0., 8., 3.], [0., 0., 1.]])):
            with self.subTest(field=field):
                original = self.new_selection[field]
                self.new_selection[field] = value; self.refresh_new()
                with self.assertRaisesRegex(ValueError, 'actual camera.yaml'):
                    self.call()
                self.new_selection[field] = original
        self.refresh_new()
        camera = self.new_export/'orbslam3.yaml'
        camera.write_text(camera.read_text().replace('Stereo.b: 0.06', 'Stereo.b: 0.07'))
        (self.new/'camera.yaml').write_bytes(camera.read_bytes())
        self.new_selection['calibration_sha256'] = self.sha(camera)
        self.new_selection['baseline_m'] = self.new_manifest['camera']['baseline_m'] = .07
        self.refresh_new()
        with self.assertRaisesRegex(ValueError, 'baseline changed'):
            self.call()

    def test_rejects_changed_source_file_and_different_recording(self):
        self.new_manifest['bag'] = '/other/recording'; self.refresh_new()
        with self.assertRaisesRegex(ValueError, 'recording'):
            self.call()
        self.new_manifest['bag'] = '/same/recording'; self.refresh_new()
        (self.old_export/'imu.csv').write_text('changed source')
        with self.assertRaisesRegex(ValueError, 'Source file changed'):
            self.call()

    def test_rejects_replaced_pair_identity_even_with_identical_pixels(self):
        alternate = self.new_export/'other.png'
        alternate.write_bytes((self.old_export/'left/100.png').read_bytes())
        path = self.new_export/'stereo.csv'
        path.write_text(path.read_text().replace('left/100.png', 'other.png'))
        with self.assertRaisesRegex(ValueError, 'raw image-pair identities'):
            self.call()

    def test_rejects_model_weights_options_and_post_inference_config_changes(self):
        self.settings['iterations'] = 25
        with self.assertRaisesRegex(ValueError, 'options differ'):
            self.call()
        self.settings['iterations'] = 24
        original = self.checkpoint.read_bytes(); self.checkpoint.write_bytes(b'new weights')
        with self.assertRaisesRegex(ValueError, 'options differ'):
            self.call()
        self.checkpoint.write_bytes(original)
        (self.root/'cfg.yaml').write_text('vit_size: different\n')
        with self.assertRaisesRegex(ValueError, 'cfg.yaml changed'):
            self.call()


if __name__ == '__main__':
    unittest.main()
