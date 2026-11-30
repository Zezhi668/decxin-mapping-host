"""Snapshot review must preserve source provenance and withhold the same images."""
import json
from pathlib import Path
import tempfile
import unittest

from evaluate_snapshot import prepare_snapshot, select_frames, sha256


class SnapshotTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root/'training'; self.source.mkdir()
        self.model = self.source/'model'; (self.model/'nerfstudio_models').mkdir(parents=True)
        (self.model/'config.yml').write_text('fixture config')
        self.checkpoint = self.model/'nerfstudio_models/step-000029999.ckpt'
        self.checkpoint.write_bytes(b'completed-fixture-checkpoint')
        self.status = dict(mapper='DN-Splatter', gaussian_trained=True, pose_optimization=False, profile='constrained',
                           config_path=str(self.model/'config.yml'))
        self.save('RunStatus.json', self.status)
        self.save('FrameVerification.json', dict(post_training_checked=True))
        self.save('DatasetReview.json', {})
        self.save('ConstraintCheck.json', dict(passed=True))
        self.save('TrainingSettings.json', dict(profile='constrained'))
        self.save('DepthSupervision.json', dict(heldout_depth_used_for_training=False))
        (self.source/'InputKeyFrameTrajectory.txt').write_text('fixture trajectory')
        self.resources = self.root/'resources.json'
        self.resources.write_text(json.dumps(dict(exit_code=0, budget_exceeded=None,
            command=['python3', 'train_offline.py', 'dataset', str(self.source)])))

    def save(self, name, value):
        (self.source/name).write_text(json.dumps(value))

    def test_snapshot_preserves_source_status_checkpoint_and_rig_export(self):
        trajectory = self.source/'OptimizedKeyFrameTrajectory.txt'; trajectory.write_text('optimized trajectory')
        self.save('StereoRigPoseCheck.json', dict(heldout_pairs_fixed=True))
        self.save('RunStatus.json', dict(self.status, pose_optimization=True, dense_trajectory=str(trajectory)))
        original = {p: sha256(p) for p in self.source.rglob('*') if p.is_file()}
        output = self.root/'snapshot'
        status, _, _, checkpoint, provenance = prepare_snapshot(self.source, output, self.resources)
        self.assertEqual(original, {p: sha256(p) for p in original})
        self.assertEqual((output/'SourceRunStatus.json').read_bytes(), (self.source/'RunStatus.json').read_bytes())
        self.assertEqual(sha256(checkpoint), sha256(self.checkpoint))
        self.assertEqual(provenance['source_checkpoint_sha256'], sha256(self.checkpoint))
        self.assertEqual(status['dense_trajectory'], str(output/'OptimizedKeyFrameTrajectory.txt'))
        self.assertEqual(sha256(Path(status['dense_trajectory'])), sha256(trajectory))
        self.assertFalse(status['training_performed_here'])
        self.assertIn('TrainingSettings.json', provenance['copied_metadata_sha256'])
        self.assertIn('DepthSupervision.json', provenance['copied_metadata_sha256'])

    def test_rejects_unfinished_unrelated_failed_and_in_source_outputs(self):
        output = self.root/'snapshot'
        self.save('FrameVerification.json', dict(post_training_checked=False))
        with self.assertRaisesRegex(ValueError, 'successfully completed'):
            prepare_snapshot(self.source, output, self.resources)
        self.assertFalse(output.exists())
        self.save('FrameVerification.json', dict(post_training_checked=True))
        self.resources.write_text(json.dumps(dict(exit_code=0, budget_exceeded=None, command=['another-run'])))
        with self.assertRaisesRegex(ValueError, 'does not identify'):
            prepare_snapshot(self.source, output, self.resources)
        with self.assertRaisesRegex(ValueError, 'outside'):
            prepare_snapshot(self.source, self.source/'snapshot', self.resources)
        self.resources.write_text(json.dumps(dict(exit_code=0, budget_exceeded='peak_gpu_mib', command=[str(self.source)])))
        with self.assertRaisesRegex(ValueError, 'successfully completed'):
            prepare_snapshot(self.source, output, self.resources)
        self.assertFalse(output.exists())

    def test_previous_view_list_preserves_order_and_rejects_training_leakage(self):
        meta = dict(frames=[dict(file_path=name) for name in ('train', 'val_a', 'val_b', 'val_c')],
                    val_filenames=['val_a', 'val_b', 'val_c'])
        previous = dict(model=dict(views=[dict(view=name) for name in ('val_c', 'val_a')]))
        self.assertEqual([f['file_path'] for f in select_frames(meta, 144, previous)], ['val_c', 'val_a'])
        for invalid in (['train'], ['val_a', 'val_a'], []):
            with self.assertRaises(ValueError):
                select_frames(meta, 144, dict(model=dict(views=[dict(view=name) for name in invalid])))


if __name__ == '__main__':
    unittest.main()
