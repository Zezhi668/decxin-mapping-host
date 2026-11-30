import csv
import json
import math
from pathlib import Path
import tempfile
import unittest

from correct_legacy_gyro import correct_export, FACTOR, LEGACY_DPS_PER_COUNT


class CorrectLegacyGyroTest(unittest.TestCase):
    def make_source(self, root):
        source = root / 'original'
        source.mkdir()
        for name in ('left', 'right'):
            (source / name).mkdir()
        for name in ('stereo.csv', 'orbslam3.yaml', 'source_calibration.yaml'):
            (source / name).write_text(name + '\n')
        unit = LEGACY_DPS_PER_COUNT * math.pi / 180
        (source / 'imu.csv').write_text(
            'stamp_ns,gx,gy,gz,ax,ay,az\n'
            f'1793410171000000001,{1000*unit},{-2000*unit},0,1.20,-3.40,9.81\n')
        (source / 'export_manifest.json').write_text(json.dumps(
            {'imu_samples': 1, 'imu_units': 'gyro rad/s; acceleration m/s^2'}))
        return source

    def test_restores_physical_units_without_touching_recorded_data(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = self.make_source(root)
            original = (source / 'imu.csv').read_bytes()
            report = correct_export(source, root / 'fixed', 'legacy-1000-over-32768')
            row = list(csv.reader((root / 'fixed/imu.csv').read_text().splitlines()))[1]
            self.assertEqual(row[0], '1793410171000000001')
            self.assertAlmostEqual(float(row[1]), math.radians(35), places=12)
            self.assertAlmostEqual(float(row[2]), math.radians(-70), places=12)
            self.assertEqual(row[4:], ['1.20', '-3.40', '9.81'])
            self.assertEqual(report['gyro_multiplier'], FACTOR)
            self.assertEqual((source / 'imu.csv').read_bytes(), original)
            self.assertEqual((root / 'fixed/left').resolve(), source / 'left')
            with self.assertRaisesRegex(ValueError, 'already been corrected'):
                correct_export(root / 'fixed', root / 'twice', 'legacy-1000-over-32768')
            self.assertFalse((root / 'twice').exists())

    def test_rejects_new_decoder_values_even_without_marker(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = self.make_source(root)
            path = source / 'imu.csv'
            rows = list(csv.reader(path.read_text().splitlines()))
            rows[1][1] = str(math.radians(35))
            with path.open('w') as stream:
                csv.writer(stream).writerows(rows)
            with self.assertRaisesRegex(ValueError, 'quantization'):
                correct_export(source, root / 'fixed', 'legacy-1000-over-32768')
            self.assertFalse((root / 'fixed').exists())


if __name__ == '__main__':
    unittest.main()
