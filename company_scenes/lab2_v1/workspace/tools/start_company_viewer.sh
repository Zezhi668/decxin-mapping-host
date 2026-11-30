#!/usr/bin/env bash
# Live dense-map viewer; camera/SI/UART are launched separately.
set -eo pipefail
workspace="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$workspace"
source /opt/ros/humble/setup.bash
source "$workspace/orb_slam3_si/install/local_setup.bash"
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}" ROS_LOCALHOST_ONLY=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
exec python3 -m mapping_host.mission.portable --live "$@"
