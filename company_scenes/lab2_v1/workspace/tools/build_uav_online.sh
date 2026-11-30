#!/usr/bin/env bash
# Build native SUPER in a workspace copy, then DECXIN and the telemetry bridge.
set -eo pipefail
UAV_WORKSPACE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
SUPER_SOURCE="${SUPER_SOURCE:-/home/gkk/super_ws/src/SUPER}"
UAV_NATIVE_BUILD="$UAV_WORKSPACE/build_uav_native"
UAV_NATIVE_SOURCE="$UAV_NATIVE_BUILD/src/SUPER"
source /opt/ros/humble/setup.bash
export CMAKE_BUILD_PARALLEL_LEVEL=1 MAKEFLAGS=-j1
mkdir -p "$UAV_NATIVE_BUILD/src"
if [[ ! -d "$UAV_NATIVE_SOURCE" ]]; then
    python3 - "$SUPER_SOURCE" "$UAV_NATIVE_SOURCE" <<'PY'
from pathlib import Path
import shutil
import sys
source, destination = map(Path, sys.argv[1:])
if not (source / 'scripts/select_ros_version.sh').is_file():
    raise SystemExit('SUPER_SOURCE must point to the official HKU-MARS/SUPER source checkout')
shutil.copytree(source, destination, ignore=shutil.ignore_patterns('.git', 'build', 'install', 'log', 'logs', '__pycache__'))
PY
fi
if [[ ! -f "$UAV_NATIVE_SOURCE/.uav_ros2_selected" ]]; then
    (cd "$UAV_NATIVE_SOURCE" && bash scripts/select_ros_version.sh ROS2)
    touch "$UAV_NATIVE_SOURCE/.uav_ros2_selected"
fi
for patch_name in super_absolute_config_path super_ros2_odometry_velocity super_ros2_timestamp_pairing super_humble_build_compat; do
    patch_file="$UAV_WORKSPACE/src/uav_super_bridge/patches/$patch_name.patch"
    if git -C "$UAV_NATIVE_SOURCE" apply --check "$patch_file"; then
        git -C "$UAV_NATIVE_SOURCE" apply "$patch_file"
    elif ! git -C "$UAV_NATIVE_SOURCE" apply --reverse --check "$patch_file"; then
        echo "SUPER source is incompatible with $patch_file" >&2
        exit 1
    fi
done
mkdir -p "$UAV_NATIVE_SOURCE/super_planner/log/replan_logs" "$UAV_NATIVE_SOURCE/super_planner/log/cmd_logs"
colcon --log-base "$UAV_WORKSPACE/log_uav_native" build \
    --base-paths "$UAV_NATIVE_SOURCE/super_planner" "$UAV_NATIVE_SOURCE/rog_map" \
                 "$UAV_NATIVE_SOURCE/mars_uav_sim/mars_quadrotor_msgs" \
    --packages-up-to super_planner --executor sequential --merge-install \
    --build-base "$UAV_NATIVE_BUILD/packages" --install-base "$UAV_WORKSPACE/install_uav_native" \
    --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF
bash "$UAV_WORKSPACE/build_slam_decxin.sh"
source "$UAV_WORKSPACE/install_decxin/local_setup.bash"
colcon --log-base "$UAV_WORKSPACE/log_uav_bridge" build \
    --base-paths "$UAV_WORKSPACE/src/robot_interfaces" "$UAV_WORKSPACE/src/uav_super_bridge" \
    --packages-select robot_interfaces uav_super_bridge --executor sequential \
    --build-base "$UAV_WORKSPACE/build_uav_bridge" --install-base "$UAV_WORKSPACE/install_uav_bridge" \
    --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF
echo "Online pipeline built. Source $UAV_WORKSPACE/install_uav_bridge/local_setup.bash and launch uav_super_bridge bridge.launch.py"
