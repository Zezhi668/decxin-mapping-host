"""Metric offset, RGB order and PLY round-trip through real TSDF integration."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np

from geometry import CV_FROM_GL
from prepare_dataset import sha256


class ColorFusionTest(unittest.TestCase):
    def test_known_colored_plane_keeps_world_coordinates(self):
        from plyfile import PlyData
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); data = root/'data'; native = root/'native'
            data.mkdir(); native.mkdir()
            (native/'Map.osa').write_bytes(b'Synthetic test atlas identity')
            (native/'InputManifest.json').write_text('{}')
            (data/'InputKeyFrameTrajectory.txt').write_text('fixture\n')
            frames = []
            for i in range(4):
                T = np.eye(4); T[:3, 3] = [1+i*.1, -2, 3]
                cv2.imwrite(str(data/f'{i}.png'), np.full((128, 128, 3), [10, 30, 220], np.uint8))
                np.save(data/f'{i}.npy', np.full((128, 128), 2., np.float32))
                frames.append(dict(file_path=f'{i}.png', depth_file_path=f'{i}.npy', transform_matrix=(T @ CV_FROM_GL).tolist()))
            (data/'selection.json').write_text(json.dumps(dict(native_run=str(native),
                native_frame='fixture', atlas_sha256=sha256(native/'Map.osa'),
                trajectory_sha256=sha256(data/'InputKeyFrameTrajectory.txt'))))
            (data/'transforms.json').write_text(json.dumps(dict(w=128, h=128, fl_x=90., fl_y=90., cx=64., cy=64., frames=frames)))
            result = subprocess.run([sys.executable, str(Path(__file__).with_name('fuse_color_cloud.py')),
                str(data), str(root/'fusion')], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            v = PlyData.read(root/'fusion/point_cloud.ply')['vertex'].data
            self.assertGreater(len(v), 10000)
            np.testing.assert_allclose(v['z'], 5., atol=.021)
            self.assertGreater(float(v['x'].max()), 2.)
            self.assertLess(float(v['y'].mean()), -1.8)
            for name, expected in [('red', 220), ('green', 30), ('blue', 10)]:
                np.testing.assert_allclose(v[name], expected, atol=1)
            report = json.loads((root/'fusion/Review.json').read_text())
            self.assertEqual(report['world_scale'], 1.)
            self.assertEqual(report['atlas_sha256'], sha256(native/'Map.osa'))


if __name__ == '__main__':
    unittest.main()
