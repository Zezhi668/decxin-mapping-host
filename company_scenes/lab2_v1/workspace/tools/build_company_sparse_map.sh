#!/usr/bin/env bash
# Replay a complete finalized recording into a fresh SI atlas and sparse map.
set -eo pipefail
workspace="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
    cat <<'HELP'
Usage: bash tools/build_company_sparse_map.sh BAG --output NEW_DIR [options]

  --max-fps FPS       Tracking frames per recorded second (default 10)
  --playback-rate N   Sensor-time pacing; 0 runs as fast as acknowledged (default)
  --calibration-profile ID
                      Optional assertion that this rig matches the saved snapshot
  --check             Validate complete bag, saved calibration and runtime only

Uses the bag's decxin/decxin_slam.yaml, all sensor time (no 30-second trim),
stereo_inertial tracking and unchanged recorded IMU units. Creates a NEW output
with report.json/runtime.log and run/Map_visual.osa plus matching per-map cloud
and trajectories. No physical camera or UART is opened. Stop live SLAM first.
The company may send only the finalized bag; our operator runs this SI stage.
See tools/prepare_company_reconstruction.py for the SI-to-GPU-input workflow.
HELP
    exit 0
fi
for setup in /opt/ros/humble/setup.bash \
    "$workspace/install_decxin/local_setup.bash" \
    "$workspace/install_uav_bridge/local_setup.bash" \
    "$workspace/orb_slam3_si/install/local_setup.bash"; do
    [[ -f "$setup" ]] || { echo "Required setup missing: $setup" >&2; exit 1; }
    source "$setup"
done
export ROS_LOCALHOST_ONLY=1
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-95}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
exec python3 - "$workspace" "$@" <<'PY'
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

root = Path(sys.argv.pop(1))
parser = argparse.ArgumentParser(prog='build_company_sparse_map.sh', description='Build a fresh stereo-inertial sparse map from the entire finalized recording.')
parser.add_argument('bag', type=Path)
parser.add_argument('--output', type=Path, required=True)
parser.add_argument('--max-fps', type=float, default=10.)
parser.add_argument('--playback-rate', type=float, default=0.)
parser.add_argument('--calibration-profile', choices=('decxin_01', 'decxin_02', 'decxin_03'),
                    help='Verify the bag calibration matches this profile; never replace the bag snapshot')
parser.add_argument('--check', action='store_true')
args = parser.parse_args()
bag = args.bag.expanduser().resolve()
if (bag/'.recording_incomplete').exists():
    parser.error('Recording is not finalized; stop/recover the recorder before mapping')
sys.path.insert(0, str(root/'tools'))
from decxin_bag_metadata import read_metadata
read_metadata(bag)  # Checks the complete split list and committed message counts.
settings = bag/'decxin/decxin_slam.yaml'
if not settings.is_file() or not settings.stat().st_size:
    parser.error('Bag has no saved calibration: ' + str(settings))
settings_hash = hashlib.sha256(settings.read_bytes()).hexdigest()
if args.calibration_profile:
    selected = Path(subprocess.check_output([sys.executable, str(root/'tools/decxin_calibration.py'),
        'resolve', args.calibration_profile], text=True).strip())
    if hashlib.sha256(selected.read_bytes()).hexdigest() != settings_hash:
        parser.error('Bag calibration does not match '+args.calibration_profile+'; the recorded snapshot is authoritative')
association = bag/'decxin/company_scene.json'
if association.is_file():
    identity = json.loads(association.read_text())
    if not identity.get('finalized'):
        parser.error('Scene association marks the capture incomplete; review recorder logs')
    if identity.get('imu_convention') != 'recorded':
        parser.error('This launcher accepts current recorded IMU units only')
    if identity.get('settings_sha256') != settings_hash:
        parser.error('Saved calibration differs from the recording association')
binary = root/'orb_slam3_si/install/lib/orb_slam3_si/orb_slam3_si_node'
if not binary.is_file():
    parser.error('Installed SI executable is missing: ' + str(binary))
command = [sys.executable, str(root/'orb_slam3_si/scripts/replay.py'), str(bag),
    '--output', str(args.output.expanduser().resolve()), '--settings', str(settings),
    '--executable', str(binary), '--tracking-mode', 'stereo_inertial', '--full-bag',
    '--imu-conversion', 'recorded', '--max-fps', str(args.max_fps),
    '--playback-rate', str(args.playback_rate)]
if args.check:
    command += ['--check']
raise SystemExit(subprocess.call(command))
PY
