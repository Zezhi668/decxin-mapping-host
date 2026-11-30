"""Physical convention and invalid-geometry regressions; no GPU is required."""
import argparse
from decimal import Decimal
import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from geometry import CV_FROM_GL, depth_normals, multiview_filter, overlap_neighbors, right_camera, stereo_depth
from prepare_dataset import finalize, select, sha256


class StereoGeometryTest(unittest.TestCase):
    def setUp(self):
        self.K = np.array([[100., 0, 31.5], [0, 100., 23.5], [0, 0, 1.]])

    def test_metric_disparity_and_left_right_occlusion(self):
        left = np.full((48, 64), 8., np.float32)
        dl, dr = stereo_depth(left, left, self.K, .1)
        np.testing.assert_allclose(dl[:, 9:], 1.25)
        self.assertFalse(dl[:, :8].any())
        self.assertFalse(dr[:, -8:].any())
        rejected, _ = stereo_depth(left, left*2, self.K, .1)
        self.assertFalse(rejected.any())

    def test_free_space_floaters_rejected_and_plane_retained(self):
        pose = np.eye(4)
        neighbor = np.eye(4)
        neighbor[0, 3] = .1
        plane = np.full((48, 64), 2., np.float32)
        valid, _ = multiview_filter(plane, pose, [(plane, neighbor)], self.K)
        np.testing.assert_allclose(valid[3:-3, 8:-8], 2.)
        floating, _ = multiview_filter(plane/2, pose, [(plane, neighbor)], self.K)
        self.assertFalse(floating.any())
        unsupported, _ = multiview_filter(plane, pose, [], self.K)
        self.assertFalse(unsupported.any())

    def test_gl_camera_normals_and_depth_holes(self):
        plane = np.full((48, 64), 2., np.float32)
        plane[20, 20] = 0
        normals, valid = depth_normals(plane, self.K)
        np.testing.assert_allclose(normals[10, 10], [0, 0, 1], atol=1e-6)
        self.assertFalse(valid[19:22, 19:22].any())

    def test_stationary_tail_finds_prior_baseline_without_validation_leakage(self):
        plane = np.full((48, 64), 2., np.float32)
        poses = [np.eye(4) for _ in range(12)]
        poses[0][0, 3] = .12
        poses[1][0, 3] = .10
        poses[2][0, 3] = .08
        # The nearest baseline is a held-out exposure; it must be excluded.
        selected = overlap_neighbors(plane, poses[-1], poses, 11, self.K, excluded={2})
        self.assertEqual(selected, [1, 0])
        filtered, _ = multiview_filter(plane, poses[-1], [(plane, poses[j]) for j in selected], self.K)
        np.testing.assert_allclose(filtered[3:-3, 8:-8], 2.)

    def test_overlap_neighbors_reject_far_and_opposite_views(self):
        plane = np.full((48, 64), 2., np.float32)
        poses = [np.eye(4) for _ in range(4)]
        poses[1][0, 3] = 2.
        poses[2][0, 3] = .1
        poses[2][:3, :3] = np.diag([-1., 1., -1.])
        poses[3][0, 3] = 1.4  # Same orientation, but the small image has no overlap.
        self.assertEqual(overlap_neighbors(plane, poses[0], poses, 0, self.K), [])

    def test_stereo_baseline_follows_camera_not_world_axes(self):
        pose = np.eye(4)
        pose[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
        pose[:3, 3] = [3, 4, 5]
        np.testing.assert_allclose(right_camera(pose, .1)[:3, 3], [3, 4.1, 5])
        np.testing.assert_allclose((pose @ CV_FROM_GL) @ CV_FROM_GL, pose)


class DatasetContractTest(unittest.TestCase):
    def test_fixed_world_units_stereo_pair_holdout_and_provenance(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, native, out = [root/name for name in ('source', 'native', 'output')]
            source.mkdir()
            native.mkdir()
            manifest = '{"fixture":true}\n'
            (source/'export_manifest.json').write_text(manifest)
            (native/'InputManifest.json').write_text(manifest)
            (native/'Map.osa').write_bytes(b'Atlas is only hashed, never rewritten by dataset export')
            (native/'RunStatus.json').write_text('{"stereo_inertial":true}')
            (native/'NativeMaps.json').write_text('{"maps":[{"map_id":7,"init_kf_id":19,"imu_initialized":true,"keyframes":8}]}')
            (source/'orbslam3.yaml').write_text('%YAML:1.0\nCamera1.fx: 100.\nCamera1.fy: 100.\nCamera1.cx: 31.5\nCamera1.cy: 23.5\nCamera.width: 64\nCamera.height: 48\nStereo.b: 0.1\n')
            image = np.full((48, 64, 3), 127, np.uint8)
            cv2.imwrite(str(source/'left.png'), image)
            cv2.imwrite(str(source/'right.png'), image)
            stamps = [1793435611000000000+i*100000000 for i in range(8)]
            (source/'stereo.csv').write_text('stamp_ns,left,right,raw_stamp_ns\n'+''.join(f'{t},left.png,right.png,{t}\n' for t in stamps))
            trajectory = native/'map_7_19_KeyFrameTrajectory.txt'
            trajectory.write_text(''.join(f'{Decimal(t)/Decimal(10**9)} {3+i*.05} 4 1 0 0 0 1\n' for i, t in enumerate(stamps)))
            select(argparse.Namespace(dataset=source, native_run=native, output=out,
                                      start_seconds=0, end_seconds=10, max_keyframes=0))
            selected = json.loads((out/'selection.json').read_text())
            for frame in selected['frames']:
                for side in ('left', 'right'):
                    np.save(out/'raw_depth'/(frame['id']+'_'+side+'.npy'), np.full((48, 64), 2., np.float32))
            (out/'DepthStatus.json').write_text(json.dumps({'selection_sha256': sha256(out/'selection.json')}))
            finalize(argparse.Namespace(output=out, minimum_support=1, minimum_baseline=.025,
                                        seed_stride=2, max_seed_points=20000, voxel_size=.01,
                                        eval_every=4, preview_far=10.))
            data = json.loads((out/'transforms.json').read_text())
            left, right = [np.asarray(frame['transform_matrix']) @ CV_FROM_GL for frame in data['frames'][:2]]
            np.testing.assert_allclose(left[:3, 3], [3, 4, 1])
            np.testing.assert_allclose(right[:3, 3], [3.1, 4, 1])
            train, val = set(data['train_filenames']), set(data['val_filenames'])
            self.assertFalse(train & val)
            for frame in selected['frames']:
                pair = {f'images/{frame["id"]}_{s}.png' for s in ('left', 'right')}
                self.assertTrue(pair <= train or pair <= val)
            self.assertEqual(sha256(trajectory), sha256(out/'InputKeyFrameTrajectory.txt'))
            self.assertEqual(selected['native_frame'], 'reference_map_7_19')
            np.testing.assert_allclose(data['applied_transform'], np.eye(4)[:3])
            # A second export cannot silently replace an already finalized dataset.
            with self.assertRaises(ValueError):
                finalize(argparse.Namespace(output=out, minimum_support=1, minimum_baseline=.025,
                                            seed_stride=2, max_seed_points=20000, voxel_size=.01,
                                            eval_every=4, preview_far=10.))


if __name__ == '__main__':
    unittest.main()
