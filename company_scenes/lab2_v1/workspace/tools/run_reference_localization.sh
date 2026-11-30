#!/usr/bin/env bash
# Camera driver runs separately. This session publishes no legacy/UART vehicle state.
set -eo pipefail
workspace="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
catalog="${DECXIN_REFERENCE_SCENES:-$workspace/maps/demo_scenes.json}"
usage() {
  cat <<'HELP'
Usage: run_reference_localization.sh SCENE_OR_BUNDLE [MAX_FPS=7] --calibration-profile ID [--check]
       run_reference_localization.sh --list

Diagnostic localization: an existing camera driver supplies live stereo + IMU.
Select decxin_01, decxin_02 or decxin_03 for the attached physical rig, or set
DECXIN_CALIBRATION_PROFILE. The reference creator's calibration stays metadata;
live tracking always uses the selected rig's measured profile.

This launcher publishes no navigation RobotState/UART and opens no camera itself.
Use the company live launcher for the full camera + navigation + viewer pipeline.
--check resolves scene/profile and shows ROS launch arguments without starting
SLAM, the mission service, camera or UART. --list and --help require no profile.
DECXIN_REFERENCE_SCENES overrides maps/demo_scenes.json.
HELP
}
fail() { echo "ERROR: $*" >&2; exit 2; }
profile="${DECXIN_CALIBRATION_PROFILE:-}"
check=false
list=false
positionals=()
while (($#)); do
  case "$1" in
    --help|-h) usage; exit 0 ;;
    --list) list=true; shift ;;
    --check) check=true; shift ;;
    --calibration-profile)
      [[ $# -ge 2 && -n "$2" && "$2" != -* ]] || fail '--calibration-profile requires a unit ID'
      profile="$2"; shift 2 ;;
    --calibration-profile=*)
      profile="${1#*=}"
      [[ -n "$profile" ]] || fail '--calibration-profile requires a unit ID'
      shift ;;
    -*) fail "Unknown option: $1 (use --help)" ;;
    *) positionals+=("$1"); shift ;;
  esac
done
if [[ "$list" == true ]]; then
  [[ ${#positionals[@]} == 0 && "$check" == false ]] || fail '--list does not take a scene or --check'
  exec python3 "$workspace/tools/reference_scene.py" --catalog "$catalog" --list
fi
[[ ${#positionals[@]} -ge 1 && ${#positionals[@]} -le 2 ]] || { usage >&2; exit 2; }
[[ -n "$profile" ]] || fail 'Select the attached rig with --calibration-profile decxin_01, decxin_02 or decxin_03'
settings="$(python3 "$workspace/tools/decxin_calibration.py" --root "$workspace" resolve "$profile")"
selection="$(python3 "$workspace/tools/reference_scene.py" --catalog "$catalog" --shell "${positionals[0]}")"
mapfile -t selected <<< "$selection"
reference="${selected[0]}"
scene="${selected[1]}"
reference_map_id="${selected[2]}"
rate="${positionals[1]:-7}"
mission_port="${DECXIN_MISSION_PORT:-${selected[3]}}"
output_namespace="${DECXIN_MISSION_OUTPUT_NAMESPACE:-${selected[4]}}"
python3 - "$rate" "$mission_port" <<'PY'
import math, sys
rate, port = float(sys.argv[1]), int(sys.argv[2])
if not math.isfinite(rate) or not 1 <= rate <= 60 or not 1024 <= port <= 65535:
    raise SystemExit('Require MAX_FPS from 1 to 60 and mission port from 1024 to 65535')
PY
source /opt/ros/humble/setup.bash
source "$workspace/orb_slam3_si/install/local_setup.bash"
export ROS_LOCALHOST_ONLY=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
cd "$workspace"
launch_args=(
  tracking_mode:=stereo_inertial reference_pose_method:=pnp
  "reference_map:=$reference/atlas/Map.osa" "settings:=$settings"
  "reference_map_id:=$reference_map_id" "max_fps:=$rate" reference_localization_hz:=2.0
  visualize:=false use_viewer:=false publish_robot_state:=false publish_legacy_topics:=false
)
echo "Live calibration profile: $profile ($settings)"
if [[ "$check" == true ]]; then
  echo "Selected reference: $reference; diagnostic check only; camera driver runs separately."
  ros2 launch orb_slam3_si stereo_si.launch.py "${launch_args[@]}" \
    "output_directory:=$workspace/output/reference_localization/check_$scene" --show-args
  exit 0
fi
# One localization publisher per workspace. A conflicting standalone mission is
# checked separately below and is never killed by this launcher.
mkdir -p "$workspace/output/reference_localization"
exec 9>"$workspace/output/reference_localization/.session.lock"
flock -n 9 || { echo 'Another reference localization launcher is already running. Stop it before changing scenes.' >&2; exit 1; }
output="$(mktemp -d "$workspace/output/reference_localization/${scene}_$(date +%Y%m%d_%H%M%S)_XXXXXX")"
echo "Selected scene: $scene; mission port: $mission_port; ROS outputs: $output_namespace/*; SLAM output: $output"
mission_pid=''
cleanup() {
  if [[ -n "$mission_pid" ]]; then
    kill -TERM "$mission_pid" 2>/dev/null || true
    wait "$mission_pid" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM
probe_mission() {
  python3 "$workspace/tools/reference_scene.py" --catalog "$catalog" --check-mission \
    --mission-port "$mission_port" --output-namespace "$output_namespace" "$reference"
}
if probe_mission; then
  echo 'Using the existing mission service for this reference.'
else
  result=$?
  [[ "$result" == 3 ]] || exit "$result"
  python3 -m mapping_host.mission.onboard "$reference" --port "$mission_port" \
    --output-namespace "$output_namespace" &
  mission_pid=$!
  ready=false
  for ((attempt=0; attempt<40; attempt++)); do
    kill -0 "$mission_pid"
    if probe_mission; then ready=true; break; fi
    sleep .25
  done
  [[ "$ready" == true ]] || { echo 'Mission service did not become ready.' >&2; exit 1; }
fi
ros2 launch orb_slam3_si stereo_si.launch.py \
  "${launch_args[@]}" "output_directory:=$output"
