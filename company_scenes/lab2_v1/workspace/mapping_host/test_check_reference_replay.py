import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from check_reference_replay import assess


class ReplayConsistencyTest(unittest.TestCase):
    def test_exact_time_interpolation_and_tampered_atlas(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            atlas = root/'Map.osa'
            atlas.write_bytes(b'test atlas identity')
            digest = hashlib.sha256(atlas.read_bytes()).hexdigest()
            trajectory = root/'poses.txt'
            trajectory.write_text('1793435500.000000000 0 0 0 0 0 0 1\n'
                                  '1793435501.000000000 1 0 0 0 0 0 1\n')
            with (root/'reference_poses.csv').open('w') as stream:
                writer = csv.writer(stream)
                writer.writerow(['stamp_ns', 'frame_id', 'x', 'y', 'z', 'qx', 'qy', 'qz', 'qw'])
                writer.writerow([1793435500125000000, 'reference_map_0_0', .145, 0, 0, 0, 0, 0, 1])
                writer.writerow([1793435500875000000, 'reference_map_0_0', .895, 0, 0, 0, 0, 0, 1])
            (root/'reference_status.json').write_text(json.dumps([
                {'reference_aligned': True, 'reference_reason': 'reference_pnp_absolute'}]))
            result = assess(root, trajectory, atlas, digest)
            self.assertAlmostEqual(result['rmse_m'], .02, places=12)
            self.assertAlmostEqual(result['orientation_p95_degrees'], 0.)
            self.assertTrue(result['interpolation_warning'])
            self.assertTrue(result['published_only_accepted_absolute_pnp'])
            self.assertEqual(result['overall_status'], 'descriptive_only')
            self.assertFalse(result['independent_ground_truth'])
            for name in ('exact_timestamp_subset', 'short_interpolation_subset'):
                self.assertEqual(result[name]['observations'], 0)
                self.assertEqual(result[name]['status'], 'insufficient_observations')
                self.assertIsNone(result[name]['rmse_m'])
            self.assertEqual(result['observations_requiring_long_interpolation'], 2)
            atlas.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'atlas changed'):
                assess(root, trajectory, atlas, digest)

    def test_exact_and_short_subsets_exclude_long_gap_errors(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            atlas = root/'Map.osa'
            atlas.write_bytes(b'test atlas identity')
            digest = hashlib.sha256(atlas.read_bytes()).hexdigest()
            trajectory = root/'poses.txt'
            trajectory.write_text('1793435500.000000000 0 0 0 0 0 0 1\n'
                                  '1793435500.050000000 .05 0 0 0 0 0 1\n'
                                  '1793435500.100000000 .1 0 0 0 0 0 1\n'
                                  '1793435503.000000000 3 0 0 0 0 0 1\n')
            (root/'reference_status.json').write_text(json.dumps([
                {'reference_aligned': True, 'reference_reason': 'reference_pnp_absolute'}]))
            base = 1793435500000000000

            def save(observations):
                with (root/'reference_poses.csv').open('w') as stream:
                    writer = csv.writer(stream)
                    writer.writerow(['stamp_ns', 'frame_id', 'x', 'y', 'z', 'qx', 'qy', 'qz', 'qw'])
                    for offset, x in observations:
                        writer.writerow([base+offset, 'reference_map_0_0', x, 0, 0, 0, 0, 0, 1])

            exact = [(-2_000, .01), (50_002_000, .07), (99_998_000, .13)]
            short = [(25_000_000, .065), (75_000_000, .125), (99_000_000, .159)]
            save(sorted(exact+short+[(1_500_000_000, 100.)]))
            result = assess(root, trajectory, atlas, digest)
            self.assertEqual(result['exact_timestamp_subset']['observations'], 3)
            self.assertEqual(result['exact_timestamp_subset']['status'], 'available')
            # These are direct saved-pose comparisons, including both signs of
            # the 2 us rounding tolerance, not time-shifted interpolated poses.
            self.assertAlmostEqual(result['exact_timestamp_subset']['rmse_m'], (.0014/3)**.5, places=12)
            self.assertEqual(result['exact_timestamp_subset']['maximum_timestamp_difference_ns'], 2_000)
            self.assertEqual(result['short_interpolation_subset']['observations'], 3)
            self.assertEqual(result['short_interpolation_subset']['status'], 'available')
            self.assertAlmostEqual(result['short_interpolation_subset']['rmse_m'], (.0077/3)**.5, places=12)
            self.assertEqual(result['observations_requiring_long_interpolation'], 1)
            self.assertGreater(result['rmse_m'], 30.)

            # An exact pose at the far end of a long KF gap requires no
            # interpolation. Sparse surrounding KFs must not invalidate it.
            save([(0, 0.), (3_000_000_000, 3.)])
            result = assess(root, trajectory, atlas, digest)
            self.assertFalse(result['interpolation_warning'])
            self.assertEqual(result['maximum_reference_interpolation_gap_s'], 0.)
            self.assertEqual(result['exact_timestamp_subset']['status'], 'insufficient_observations')
            self.assertEqual(result['exact_timestamp_subset']['observations'], 2)
            self.assertEqual(result['exact_timestamp_subset']['rmse_m'], 0.)
            save([(-2_001, 0.)])
            with self.assertRaisesRegex(ValueError, 'outside the reference trajectory'):
                assess(root, trajectory, atlas, digest)


if __name__ == '__main__':
    unittest.main()
