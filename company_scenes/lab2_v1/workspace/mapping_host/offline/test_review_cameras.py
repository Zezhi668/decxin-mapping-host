"""Prevent optimized training poses leaking into the held-out quality review."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from geometry import CV_FROM_GL
from prepare_dataset import sha256
from review_offline import verify_review_cameras


class CameraReviewTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.frames = []
        for i in range(3):
            pose = np.eye(4)
            pose[0, 3] = i
            self.frames.append(dict(file_path=f'{i}_left.png', stereo_side='left',
                                    timestamp_ns=(i+1)*10**9,
                                    transform_matrix=(pose @ CV_FROM_GL).tolist()))
        (self.root/'transforms.json').write_text(json.dumps(dict(frames=self.frames,
            val_filenames=['2_left.png'])))
        check = dict(bounds_passed=True, finite=True, first_pair_fixed=True,
            heldout_pairs_fixed=True, shared_left_world_se3=True,
            heldout_rgb_used_for_pose_fitting=False, max_stereo_extrinsic_matrix_difference=1e-8,
            translation_bound_m=.03, rotation_bound_degrees=1.)
        (self.root/'StereoRigPoseCheck.json').write_text(json.dumps(check))
        self.path = self.root/'final.txt'
        self.status = dict(pose_optimization=True, dense_trajectory=str(self.path))

    def review(self, x=(0., 1.02, 2.)):
        self.path.write_text(''.join(f'{i+1}.000000000 {v} 0 0 0 0 0 1\n' for i, v in enumerate(x)))
        return verify_review_cameras(self.root, self.root, self.status,
            dict(dense_trajectory_sha256=sha256(self.path)))

    def test_bounded_training_correction_preserves_evaluation(self):
        result = self.review()
        self.assertTrue(result['heldout_cameras_unchanged'])
        self.assertAlmostEqual(result['maximum_translation_m'], .02)

    def test_heldout_or_first_pose_change_rejected_even_if_report_claims_fixed(self):
        for x in ((0., 1.02, 2.01), (.01, 1.02, 2.)):
            with self.subTest(x=x), self.assertRaisesRegex(ValueError, 'Heldout or first'):
                self.review(x)

    def test_out_of_bound_export_rejected(self):
        with self.assertRaisesRegex(ValueError, 'exceed'):
            self.review((0., 1.04, 2.))

    def test_frozen_run_needs_no_optimized_export(self):
        self.assertIsNone(verify_review_cameras(self.root, self.root, dict(pose_optimization=False), {}))


if __name__ == '__main__':
    unittest.main()
