#!/usr/bin/env python3
"""Verify installed stage scripts and all three rig profiles without opening hardware."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ('record_decxin_bag.sh', 'start_orb_slam3_si.sh', 'run_company_slam.sh',
           'tools/record_company_scene.sh', 'tools/build_company_sparse_map.sh',
           'tools/start_company_scene.sh', 'tools/start_company_viewer.sh',
           'tools/start_portable_demo.sh')
HELPERS = ('tools/decxin_calibration.py', 'tools/decxin_recording_guard.py',
           'tools/decxin_bag_metadata.py', 'tools/decxin_stop_keyboard.py',
           'tools/demo_scene.py', 'tools/reference_scene.py',
           'orb_slam3_si/scripts/replay.py', 'orb_slam3_si/scripts/bag_reader.py',
           'orb_slam3_si/scripts/imu_conversion.py')


def run(root, command):
    result = subprocess.run(command, cwd=root, text=True, capture_output=True, timeout=90)
    if result.returncode:
        raise ValueError('Check failed: '+str(command)+'\n'+(result.stdout+result.stderr)[-5000:])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene', help='Registered scene for live-launch validation; first catalog scene by default')
    parser.add_argument('--recording-root', type=Path, help='Report storage reserve for this recording filesystem')
    parser.add_argument('--report', type=Path, help='Save a machine-readable board verification report')
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT/'tools'))
    from decxin_calibration import UNITS, resolve
    from decxin_recording_guard import storage_error
    from mapping_host.mission.scenes import load_catalog, catalog_path
    hashes = {}
    for name in (*SCRIPTS, *HELPERS):
        path = ROOT/name
        if not path.is_file():
            raise ValueError('Missing stage dependency: '+str(path))
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        if name.endswith('.sh'):
            run(ROOT, ['bash', '-n', str(path)])
    profiles = {unit: {'settings': str(resolve(ROOT, unit))} for unit in UNITS}
    entries = load_catalog(catalog_path(ROOT), ROOT)
    scene = args.scene or next(iter(entries))
    if scene not in entries:
        raise ValueError('Unknown scene: '+scene)
    with tempfile.TemporaryDirectory(prefix='company-pipeline-check-') as td:
        for unit in UNITS:
            run(ROOT, ['bash', str(ROOT/'tools/record_company_scene.sh'), '--scene', 'dependency_check',
                       '--calibration-profile', unit, '--output', str(Path(td)/unit), '--check'])
            run(ROOT, ['bash', str(ROOT/'tools/start_company_scene.sh'), scene,
                       '--calibration-profile', unit, '--check'])
            profiles[unit]['record_and_live_launch_checks_passed'] = True
            profiles[unit]['settings_sha256'] = hashlib.sha256(Path(profiles[unit]['settings']).read_bytes()).hexdigest()
        run(ROOT, ['bash', str(ROOT/'tools/build_company_sparse_map.sh'), '--help'])
        run(ROOT, ['bash', str(ROOT/'tools/start_company_viewer.sh'), '--scene', scene, '--check'])
    recording_root = (args.recording_root or ROOT/'datasets_decxin').resolve()
    problem = storage_error(recording_root, 5*2**30)
    report = dict(checked_utc=datetime.now(timezone.utc).isoformat(), host=socket.gethostname(),
                  workspace=str(ROOT), software_checks_passed=True, physical_hardware_opened=False,
                  profiles=profiles, checked_scene=scene, script_sha256=hashes,
                  navigation_uart_frame='current local sparse SI map',
                  visualization_pose='separate saved-reference pose/status',
                  recording_storage=dict(directory=str(recording_root), reserve_gib=5,
                                         sufficient=problem is None, reason=problem),
                  network_configuration='company responsibility; not tested')
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    try:
        main()
    except (ValueError, OSError, KeyError, subprocess.SubprocessError) as error:
        sys.exit('Pipeline check failed: '+str(error))
