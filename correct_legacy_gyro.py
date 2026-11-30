#!/usr/bin/env python3
"""Make a new mapping export with ST LSM6DSV gyro sensitivity restored.

Only for exports recorded by the legacy 1000/32768 dps/LSB decoder.
Original bags/exports remain untouched. Images are shared via symlinks.
"""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import shutil

LEGACY_DPS_PER_COUNT = 1000.0 / 32768.0
ST_DPS_PER_COUNT = 0.035
FACTOR = ST_DPS_PER_COUNT / LEGACY_DPS_PER_COUNT
SOURCE = 'https://github.com/STMicroelectronics/lsm6dsv-pid/blob/master/lsm6dsv_reg.c'


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def correct_export(source, output, source_gyro_model):
    source, output = Path(source).resolve(), Path(output).absolute()
    if source_gyro_model != 'legacy-1000-over-32768':
        raise ValueError('Explicit legacy decoder identification is required')
    if output.exists():
        raise ValueError('Output must be a new directory')
    manifest = json.loads((source / 'export_manifest.json').read_text())
    if 'imu_correction' in manifest or (source / 'ImuCorrection.json').exists():
        raise ValueError('Input has already been corrected; refusing double correction')
    if 'gyro rad/s' not in manifest.get('imu_units', ''):
        raise ValueError('Require an exported rad/s IMU stream')
    required = ('imu.csv', 'stereo.csv', 'orbslam3.yaml', 'source_calibration.yaml')
    hashes = {name: sha256(source / name) for name in required}
    for side in ('left', 'right'):
        if not (source / side).is_dir():
            raise ValueError('Missing source image directory')
    rows = list(csv.reader((source / 'imu.csv').read_text().splitlines()))
    if not rows or rows[0] != ['stamp_ns', 'gx', 'gy', 'gz', 'ax', 'ay', 'az']:
        raise ValueError('Unexpected IMU columns')
    last_stamp, count, max_quantization_error = None, 0, 0.0
    for row in rows[1:]:
        if len(row) != 7:
            raise ValueError('Malformed IMU row')
        stamp = int(row[0])
        values = [float(x) for x in row[1:]]
        if not all(math.isfinite(x) for x in values):
            raise ValueError('Nonfinite IMU measurement')
        if last_stamp is not None and stamp <= last_stamp:
            raise ValueError('IMU stamps must increase')
        last_stamp = stamp
        for i in range(1, 4):
            raw_count = float(row[i]) / (LEGACY_DPS_PER_COUNT * math.pi / 180)
            error = abs(raw_count - round(raw_count))
            max_quantization_error = max(max_quantization_error, error)
            # Float decoder arithmetic introduces tiny roundoff, but a stream
            # already converted with ST sensitivity is not on this count grid.
            if error > 0.01 or abs(raw_count) > 32768.01:
                raise ValueError('Gyro values do not match the legacy raw-count quantization')
            row[i] = format(float(row[i]) * FACTOR, '.17g')
        count += 1
    if not count or count != manifest.get('imu_samples'):
        raise ValueError('IMU sample count disagrees with manifest')
    stream = io.StringIO(newline='')
    csv.writer(stream).writerows(rows)
    encoded = stream.getvalue().encode()
    correction = {
        'source_gyro_model': source_gyro_model,
        'target_gyro_model': 'ST LSM6DSV fs1000 35 mdps/LSB',
        'gyro_multiplier': FACTOR,
        'acceleration_multiplier': 1.0,
        'timestamps_changed': False,
        'source_export': str(source),
        'source_manifest_sha256': sha256(source / 'export_manifest.json'),
        'source_files_sha256': hashes,
        'corrected_imu_sha256': hashlib.sha256(encoded).hexdigest(),
        'samples': count,
        'maximum_legacy_quantization_error_counts': max_quantization_error,
        'manufacturer_source': SOURCE,
        'calibration_status': 'Existing camera/IMU spatial and time calibration retained for an isolation experiment; revalidation required',
    }
    output.mkdir(parents=True, exist_ok=False)
    (output / 'imu.csv').write_bytes(encoded)
    for name in required[1:]:
        shutil.copyfile(source / name, output / name)
    for side in ('left', 'right'):
        (output / side).symlink_to(source / side, target_is_directory=True)
    manifest['imu_correction'] = correction
    (output / 'ImuCorrection.json').write_text(json.dumps(correction, indent=2) + '\n')
    (output / 'export_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return correction


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--source-gyro-model', required=True,
                        choices=['legacy-1000-over-32768'])
    args = parser.parse_args()
    print(json.dumps(correct_export(args.source, args.output, args.source_gyro_model), indent=2))


if __name__ == '__main__':
    main()
