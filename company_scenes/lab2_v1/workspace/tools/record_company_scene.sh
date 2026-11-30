#!/usr/bin/env bash
# Bind a physical DECXIN rig to the existing durable ROS 2 recorder.
set -eo pipefail
workspace="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec python3 - "$workspace" "$@" <<'PY'
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys

root = Path(sys.argv.pop(1))
sys.path.insert(0, str(root/'tools'))
from decxin_bag_metadata import atomic_write
parser = argparse.ArgumentParser(prog='record_company_scene.sh', description='Record a company scene with its physical rig calibration. Ctrl+C finalizes the bag.')
parser.add_argument('--scene', required=True, help='Unique scene/capture label')
parser.add_argument('--calibration-profile', required=True, choices=('decxin_01', 'decxin_02', 'decxin_03'))
parser.add_argument('--output', type=Path, required=True, help='New bag directory; never overwrites an existing recording')
parser.add_argument('--duration', type=int, help='Optional positive integer recording duration; otherwise stop with Ctrl+C')
parser.add_argument('--existing-driver', action='store_true', help='Use the existing driver in this ROS domain')
parser.add_argument('--check', action='store_true', help='Check profile and recorder installation without opening camera or creating output')
args = parser.parse_args()
if not args.scene.strip() or (args.duration is not None and args.duration <= 0):
    parser.error('Require a nonempty scene label and a positive --duration')
args.output = args.output.expanduser().resolve()
if args.output.exists() or args.output.is_symlink():
    parser.error('Output already exists; choose a new bag directory: ' + str(args.output))
settings = Path(subprocess.check_output([sys.executable, str(root/'tools/decxin_calibration.py'),
    'resolve', args.calibration_profile], text=True).strip())
profile_manifest = json.loads((settings.parent/'manifest.json').read_text())
settings_hash = hashlib.sha256(settings.read_bytes()).hexdigest()
command = ['bash', str(root/'record_decxin_bag.sh'), '--output', str(args.output),
    '--calibration-profile', args.calibration_profile]
if args.duration is not None:
    command += ['--duration', str(args.duration)]
if args.existing_driver:
    command += ['--existing-driver']
if args.check:
    command += ['--check']
env = dict(os.environ, ROS_WS=str(root), SLAM_SETTINGS=str(settings))
print(f'Scene: {args.scene}; rig: {args.calibration_profile}; calibration: {settings}', flush=True)
# A separate session lets this parent forward Ctrl+C once. The recorder owns
# driver/rosbag shutdown, durable checkpoints and storage/message watchdogs.
child = subprocess.Popen(command, env=env, start_new_session=True)
def forward(signum, frame):
    if child.poll() is None:
        child.send_signal(signum)
signal.signal(signal.SIGINT, forward)
signal.signal(signal.SIGTERM, forward)
status = child.wait()
if not args.check and (args.output/'metadata.yaml').is_file():
    saved = args.output/'decxin/decxin_slam.yaml'
    if not saved.is_file() or hashlib.sha256(saved.read_bytes()).hexdigest() != settings_hash:
        raise SystemExit('Recording calibration snapshot is missing or differs from the selected profile; keep bag/logs for review')
    evidence = {
        'schema': 'decxin_company_capture_v1', 'scene': args.scene,
        'physical_rig': args.calibration_profile, 'settings_sha256': settings_hash,
        'calibration_manifest': profile_manifest, 'bag': str(args.output),
        'completed_at_utc': datetime.now(timezone.utc).isoformat(),
        'recorder_exit_code': status,
        'finalized': status == 0 and not (args.output/'.recording_incomplete').exists(),
        'imu_convention': 'recorded', 'header_stamps_modified': False,
        'camera_timeshift_applied_during_recording': False,
    }
    target = args.output/'decxin/company_scene.json'
    atomic_write(target, json.dumps(evidence, indent=2)+'\n')
    print('Scene association: ' + str(target), flush=True)
if status:
    raise SystemExit(status if status > 0 else 128-status)
PY
