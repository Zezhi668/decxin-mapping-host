#!/usr/bin/env python3
"""Preserve DECXIN calibrations, prepare unit sessions, and transfer profiles offline."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import socket
import sys
import tarfile
import tempfile
import uuid

ROOT = Path(__file__).resolve().parents[1]
UNITS = ('decxin_01', 'decxin_02', 'decxin_03')
CAL = Path('calibration/decxin')
CONFIGS = ('orb_slam3_si/config', 'orb_slam3_si/install/share/orb_slam3_si/config',
           'src/orbslam3_decxin/config',
           'install_decxin/orbslam3_decxin/share/orbslam3_decxin/config')
SCRIPTS = ('start_orb_slam3_si.sh', 'run_company_slam.sh',
           'start_decxin_calibration_capture.sh', 'run_decxin_imu_calibration.sh',
           'record_decxin_bag.sh')
TOOL_NAMES = ('decxin_calibration.py', 'generate_decxin_aprilgrid.py',
              'prepare_decxin_aprilgrid.py',
              'capture_decxin_calibration.py', 'calibrate_decxin_aprilgrid.py',
              'calibrate_decxin_stereo.py', 'prepare_decxin_kalibr.py',
              'export_decxin_recalibration.py', 'decxin_recording_guard.py',
              'decxin_bag_metadata.py', 'decxin_imu_health.py',
              'validate_decxin_calibration.py')
DOCS = ('docker/opi5plus/CALIBRATION.md',)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stamp():
    return datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '_' + uuid.uuid4().hex[:8]


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2) + '\n')
    temp.replace(path)


def copy_file(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def snapshot(root, relatives, reason):
    destination = root / CAL / 'saved_originals' / stamp()
    files = {}
    for relative in sorted(set(relatives)):
        source = root / relative
        if source.is_file():
            copy_file(source, destination / relative)
            files[str(relative)] = digest(source)
    write_json(destination / 'manifest.json', {
        'host': socket.gethostname(), 'reason': reason, 'files': files,
        'time_utc': datetime.now(timezone.utc).isoformat()})
    return destination


def initialize(root):
    marker = root / CAL / 'original_snapshot.json'
    if not marker.exists():
        files = [p.relative_to(root) for directory in CONFIGS
                 for p in (root / directory).rglob('*') if p.is_file()]
        files += [Path(p) for p in SCRIPTS if (root / p).is_file()]
        saved = snapshot(root, files, 'Original calibrations and launchers before three-unit setup')
        write_json(marker, {'snapshot': str(saved.relative_to(root)), 'host': socket.gethostname()})
    for unit in UNITS:
        directory = root / CAL / 'units' / unit
        directory.mkdir(parents=True, exist_ok=True)
        if not (directory / 'manifest.json').exists():
            settings = directory / 'orb_slam3_si.yaml'
            settings.write_text('%YAML:1.0\n---\n'
                                '# Pending measured stereo + IMU calibration for ' + unit + '.\n'
                                '# Deliberately contains no borrowed camera/IMU matrices.\n'
                                'Calibration.status: "pending"\nCalibration.unit: "' + unit + '"\n')
            write_json(directory / 'manifest.json', {
                'unit': unit, 'status': 'pending', 'serial': None,
                'assignment': 'Current device camera' if unit == 'decxin_01' else 'Label physical rig before capture',
                'settings_sha256': digest(settings),
                'reason': 'Requires new unit-specific measurements; original calibration remains active'})


def validate_settings(path):
    import cv2
    import numpy as np
    fs = cv2.FileStorage(str(path), cv2.FILE_STORAGE_READ)
    if not fs.isOpened():
        raise ValueError('Cannot open OpenCV settings')
    try:
        def scalar(key):
            node = fs.getNode(key)
            if node.empty() or not np.isfinite(node.real()):
                raise ValueError('Missing/nonfinite ' + key)
            return node.real()
        def matrix(key, shape):
            value = fs.getNode(key).mat()
            if value is None or value.shape != shape or not np.all(np.isfinite(value)):
                raise ValueError('Invalid ' + key)
            return value.astype(float)
        def rotation(value):
            if not np.allclose(value @ value.T, np.eye(3), atol=1e-4) or abs(np.linalg.det(value)-1) > 1e-4:
                raise ValueError('Calibration contains an invalid rotation')
        if (scalar('Camera.width'), scalar('Camera.height')) != (640, 512):
            raise ValueError('These profiles require the calibrated 640x512 driver output')
        if scalar('Camera.fps') <= 0 or scalar('Camera.bf') <= 0 or scalar('ORBextractor.nFeatures') <= 500:
            raise ValueError('Invalid camera rate, baseline, or feature count')
        scalar('Camera.timeshift')
        body = matrix('Tbc', (4, 4)); rotation(body[:3, :3])
        if not np.allclose(body[3], [0, 0, 0, 1], atol=1e-5):
            raise ValueError('Invalid Tbc homogeneous row')
        projections = []
        for side in ('LEFT', 'RIGHT'):
            matrix(side + '.K', (3, 3)); rotation(matrix(side + '.R', (3, 3)))
            distortion = fs.getNode(side + '.D').mat()
            if distortion is None or distortion.size < 4 or not np.all(np.isfinite(distortion)):
                raise ValueError('Invalid ' + side + '.D')
            if (scalar(side + '.width'), scalar(side + '.height')) != (640, 512):
                raise ValueError('Raw image dimensions disagree')
            projections.append(matrix(side + '.P', (3, 4)))
        left, right = projections
        if not np.allclose(left[:, :3], right[:, :3], atol=1e-5) or not np.allclose(left[:, 3], 0, atol=1e-6) or right[0, 3] >= 0 or not np.allclose(right[1:, 3], 0, atol=1e-6):
            raise ValueError('Invalid horizontal stereo projections')
        for key, expected in (('fx', left[0, 0]), ('fy', left[1, 1]), ('cx', left[0, 2]), ('cy', left[1, 2]), ('bf', -right[0, 3])):
            if abs(scalar('Camera.' + key)-expected) > 1e-4:
                raise ValueError('Rectified Camera.' + key + ' disagrees with projection')
        for key in ('k1', 'k2', 'p1', 'p2'):
            if abs(scalar('Camera.' + key)) > 1e-8:
                raise ValueError('Rectified camera must have zero distortion')
        for key in ('Frequency', 'NoiseGyro', 'NoiseAcc', 'GyroWalk', 'AccWalk'):
            if scalar('IMU.' + key) <= 0:
                raise ValueError('IMU noise/rate inputs must be positive')
    finally:
        fs.release()


def resolve(root, unit):
    directory = root / CAL / 'units' / unit
    manifest = json.loads((directory / 'manifest.json').read_text())
    settings = directory / 'orb_slam3_si.yaml'
    if manifest.get('unit') != unit or manifest.get('status') != 'ready':
        raise ValueError(unit + ' is pending calibration. Original settings remain available.')
    if digest(settings) != manifest['settings_sha256']:
        raise ValueError('Profile checksum mismatch: ' + unit)
    report = directory / 'calibration_data.json'
    if manifest.get('report_sha256') and digest(report) != manifest['report_sha256']:
        raise ValueError('Calibration report checksum mismatch: ' + unit)
    if manifest.get('driver_units') != {'gyro_dps_per_lsb': 0.035, 'accel_mg_per_lsb': 0.122}:
        raise ValueError('Profile must use the corrected ST driver units')
    validate_settings(settings)
    return settings.resolve()


def session(root, args):
    initialize(root)
    if args.target not in ('screen', 'a3', 'a4'):
        raise ValueError('Target must be screen, a3, or a4')
    target_dir = root / CAL / 'targets' / args.target
    target = json.loads((target_dir / 'target.json').read_text())
    measured_tag_mm = args.measured_tag_mm
    if measured_tag_mm is None:
        if not target.get('physical_size_verified'):
            raise ValueError('Measure the screen first, or pass --measured-tag-mm after measuring a tag')
        measured_tag_mm = target['tag_size_m'] * 1000
    if measured_tag_mm <= 0 or not __import__('math').isfinite(measured_tag_mm):
        raise ValueError('Measured tag side must be positive finite millimetres')
    target.update(tag_size_m=measured_tag_mm / 1000, physical_size_verified=True)
    if args.measured_tag_mm is not None:
        target.update(tag_size_basis='User measured outer black tag edge, millimetres',
                      measured_tag_size_mm=measured_tag_mm)
    destination = root / 'calibration_sessions' / (args.unit + '_' + stamp())
    destination.mkdir(parents=True)
    write_json(destination / 'target.json', target)
    write_json(destination / 'unit.json', {'unit': args.unit, 'serial': args.serial,
                                         'target': args.target, 'target_sha256': digest(destination / 'target.json')})
    (destination / 'aprilgrid.yaml').write_text(
        "target_type: 'aprilgrid'\ntagCols: %d\ntagRows: %d\ntagSize: %.12f\ntagSpacing: %.12f\n" %
        (target['tag_columns'], target['tag_rows'], target['tag_size_m'], target['tag_spacing_ratio']))
    for name in ('aprilgrid_native.png', 'aprilgrid.png'):
        if (target_dir / name).is_file():
            copy_file(target_dir / name, destination / 'aprilgrid_native.png')
            break
    print(destination)


def select(args):
    runs = {}
    for stage in ('stationary', 'stereo', 'inertial'):
        bag = getattr(args, stage).expanduser().resolve()
        if not (bag / 'metadata.yaml').is_file():
            raise ValueError('Missing ROS2 bag metadata: ' + str(bag))
        runs[stage] = {'bag': str(bag)}
    if len({r['bag'] for r in runs.values()}) != 3:
        raise ValueError('Use distinct stationary, stereo and inertial recordings')
    write_json(args.session / 'calibration_selection.json', {'runs': runs})


def adopt(root, args):
    initialize(root)
    source = args.session.expanduser().resolve()
    identity = json.loads((source / 'unit.json').read_text())
    if identity['unit'] != args.unit:
        raise ValueError('Session belongs to another physical unit')
    output = source / 'calibration'
    report_path = output / 'calibration_data.json'
    report = json.loads(report_path.read_text())
    if report.get('kalibr_fit_exit_status') != 0 or not report.get('physical_scale_verified'):
        raise ValueError('Requires a completed Kalibr fit and physically measured target')
    import yaml
    selection = json.loads((source / 'calibration_selection.json').read_text())
    if report.get('selected_recordings') is not None and report['selected_recordings'] != selection['runs']:
        raise ValueError('Exported report does not match the selected recordings')
    if report.get('unit') is not None and report['unit'] != identity:
        raise ValueError('Exported report does not match the physical unit identity')
    for stage in ('stationary', 'stereo', 'inertial'):
        parameters = yaml.safe_load((Path(selection['runs'][stage]['bag']) /
                                     'decxin/driver_parameters.yaml').read_text())
        recorded = parameters.get('/decxin_driver', parameters.get('decxin_driver', {})).get('ros__parameters', {})
        expected = {'imu_gyro_dps_per_lsb': 0.035, 'imu_accel_mg_per_lsb': 0.122,
                    'crop_code_width': 160, 'output_width': 640, 'output_height': 512}
        if any(recorded.get(key) != value for key, value in expected.items()):
            raise ValueError(stage + ' bag must record corrected IMU units and calibrated image geometry')
    stereo = report['stereo']
    if not isinstance(stereo['final_views'], int) or not isinstance(stereo['heldout_views'], int) or stereo['final_views'] < 30 or stereo['heldout_views'] < 10:
        raise ValueError('Too few independent stereo observations')
    import math
    errors = [float(stereo['heldout']['joint_reprojection']['rms_px']),
              float(stereo['heldout']['vertical_stereo']['p90_px'])]
    if any(not math.isfinite(error) or error < 0 or error > 1.5 for error in errors):
        raise ValueError('Held-out stereo error exceeds 1.5 pixels; inspect the target/capture')
    shift_difference = float(report['right_minus_left_time_shift_s'])
    if not math.isfinite(shift_difference) or abs(shift_difference) > 0.002:
        raise ValueError('Left/right timing estimates differ by more than 2 ms; review synchronization')
    settings = output / 'decxin_slam_recalibrated.yaml'
    if digest(settings) != report['native_settings_sha256']:
        raise ValueError('Exported settings differ from the calibration report')
    validate_settings(settings)
    directory = root / CAL / 'units' / args.unit
    snapshot(root, [p.relative_to(root) for p in directory.rglob('*') if p.is_file()],
             'Previous unit profile before adopting measured calibration')
    for name in ('calibration_data.json', 'calibration_data.txt', 'stereo_calibration.json'):
        if (output / name).is_file():
            copy_file(output / name, directory / name)
    copy_file(settings, directory / 'orb_slam3_si.yaml')
    for name in ('target.json', 'unit.json', 'calibration_selection.json'):
        copy_file(source / name, directory / name)
    write_json(directory / 'manifest.json', {
        'unit': args.unit, 'serial': identity.get('serial'), 'status': 'ready',
        'settings_sha256': digest(settings), 'report_sha256': digest(report_path),
        'session': str(source), 'review_note': args.review_note,
        'driver_units': {'gyro_dps_per_lsb': 0.035, 'accel_mg_per_lsb': 0.122},
        'limitations': 'Reviewed calibration; no independent ground-truth accuracy claim',
        'adopted_utc': datetime.now(timezone.utc).isoformat()})
    print(resolve(root, args.unit))


def bundle(root, output):
    initialize(root)
    relatives = [Path(p) for p in (*SCRIPTS, *DOCS)]
    relatives += [Path('tools') / name for name in TOOL_NAMES if (root / 'tools' / name).is_file()]
    transient = {'display_state.json', 'capture_request.json', 'focus_mode.json',
                 'preview_status.json', 'monitor_state.json', 'active_capture.json'}
    relatives += [p.relative_to(root) for p in (root / CAL).rglob('*')
                  if p.is_file() and '__pycache__' not in p.parts and p.name not in transient]
    output = output.expanduser().resolve(); output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise ValueError('Bundle exists; choose a new filename to preserve the earlier version')
    with tempfile.TemporaryDirectory(prefix='decxin_bundle_') as temporary:
        staging = Path(temporary) / 'decxin-calibration-kit'
        hashes = {}
        for relative in sorted(set(relatives)):
            copy_file(root / relative, staging / relative)
            hashes[str(relative)] = digest(staging / relative)
        write_json(staging / 'BundleManifest.json', {'files': hashes, 'units': UNITS})
        installer = staging / 'install.sh'
        installer.write_text('#!/usr/bin/env bash\nset -euo pipefail\n'
            'bundle_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"\n'
            'python3 "$bundle_dir/tools/decxin_calibration.py" --root "${1:-/home/gkk/ros2_ws}" import-bundle "$bundle_dir"\n')
        with tarfile.open(output, 'w:gz') as archive:
            archive.add(staging, arcname=staging.name)
    output.with_suffix(output.suffix + '.sha256').write_text(digest(output) + '  ' + output.name + '\n')
    print(output)


def import_bundle(root, source):
    source = source.expanduser().resolve()
    manifest = json.loads((source / 'BundleManifest.json').read_text())
    files = manifest['files']
    if manifest.get('units') != list(UNITS):
        raise ValueError('Bundle must identify all three unit profiles')
    for unit in UNITS:
        for name in ('manifest.json', 'orb_slam3_si.yaml'):
            if str(CAL / 'units' / unit / name) not in files:
                raise ValueError('Bundle is missing ' + unit + '/' + name)
    allowed = set(SCRIPTS) | set(DOCS) | {'tools/' + name for name in TOOL_NAMES}
    for relative, expected in files.items():
        p = Path(relative)
        if p.is_absolute() or '..' in p.parts or not (relative in allowed or p.is_relative_to(CAL)):
            raise ValueError('Unexpected bundle path: ' + relative)
        if (source / p).resolve() != source / p or (root / p).resolve() != root / p:
            raise ValueError('Bundle paths must not traverse symlinks: ' + relative)
        if digest(source / p) != expected:
            raise ValueError('Bundle checksum mismatch: ' + relative)
    for unit in UNITS:
        directory = source / CAL / 'units' / unit
        status = json.loads((directory / 'manifest.json').read_text())
        if status.get('unit') != unit or status.get('status') not in ('pending', 'ready'):
            raise ValueError('Invalid bundled unit manifest: ' + unit)
        if status['status'] == 'ready':
            resolve(source, unit)
    initialize(root)
    # Save all files that this transfer will replace, including previous profiles.
    replaced = [Path(p) for p in files if (root / p).is_file()
                and not Path(p).is_relative_to(CAL / 'saved_originals')
                and p != str(CAL / 'original_snapshot.json')]
    for relative, expected in files.items():
        if Path(relative).is_relative_to(CAL / 'saved_originals') and (root / relative).exists() and digest(root / relative) != expected:
            raise ValueError('Original snapshot collision; existing original stays preserved: ' + relative)
    saved = snapshot(root, replaced, 'Target files before offline calibration kit import')
    for relative in files:
        # The target retains its own initial-backup pointer. Source snapshots are
        # still copied so the original device calibration travels with the kit.
        if relative != str(CAL / 'original_snapshot.json'):
            copy_file(source / relative, root / relative)
    print('Installed all three unit profiles. Previous target files saved at ' + str(saved))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('init')
    commands.add_parser('list')
    p = commands.add_parser('resolve'); p.add_argument('unit', choices=UNITS)
    p = commands.add_parser('session'); p.add_argument('unit', choices=UNITS)
    p.add_argument('--target', choices=('screen', 'a3', 'a4'), default='screen')
    p.add_argument('--measured-tag-mm', type=float, help='Measured outer black tag edge; omit when target already measured')
    p.add_argument('--serial')
    p = commands.add_parser('select'); p.add_argument('--session', type=Path, required=True)
    for stage in ('stationary', 'stereo', 'inertial'):
        p.add_argument('--' + stage, type=Path, required=True)
    p = commands.add_parser('adopt'); p.add_argument('unit', choices=UNITS)
    p.add_argument('--session', type=Path, required=True)
    p.add_argument('--review-note', required=True, help='Record residual/holdout review and physical rig identity')
    p = commands.add_parser('bundle'); p.add_argument('--output', type=Path, required=True)
    p = commands.add_parser('import-bundle'); p.add_argument('directory', type=Path)
    args = parser.parse_args(); root = args.root.expanduser().resolve()
    try:
        if args.command == 'init': initialize(root)
        elif args.command == 'list':
            for unit in UNITS:
                manifest = root / CAL / 'units' / unit / 'manifest.json'
                status = json.loads(manifest.read_text())['status'] if manifest.exists() else 'missing'
                print(unit + ': ' + status)
        elif args.command == 'resolve': print(resolve(root, args.unit))
        elif args.command == 'session': session(root, args)
        elif args.command == 'select': select(args)
        elif args.command == 'adopt': adopt(root, args)
        elif args.command == 'bundle': bundle(root, args.output)
        elif args.command == 'import-bundle': import_bundle(root, args.directory)
    except (ValueError, OSError, KeyError, TypeError) as error:
        parser.exit(1, 'Calibration: ' + str(error) + '\n')


if __name__ == '__main__':
    main()
