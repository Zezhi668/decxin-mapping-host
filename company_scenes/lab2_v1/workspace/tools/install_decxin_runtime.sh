#!/usr/bin/env bash
# Finish the reviewed fix in the two existing locations outside ros2_ws.
set -euo pipefail
WORKSPACE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
ORB_ROOT="${ORB_SLAM3_ROOT:-$HOME/ORB_SLAM3}"
python3 "$WORKSPACE/tools/patch_orbslam3_shutdown.py" --root "$ORB_ROOT" --apply
python3 "$WORKSPACE/tools/patch_orbslam3_imu_reset.py" --root "$ORB_ROOT" --apply
python3 "$WORKSPACE/tools/patch_orbslam3_stereo.py" --root "$ORB_ROOT" --apply
python3 "$WORKSPACE/tools/patch_orbslam3_diagnostics.py" --root "$ORB_ROOT" --apply
python3 "$WORKSPACE/tools/patch_orbslam3_atlas_save.py" --root "$ORB_ROOT" --apply
python3 "$WORKSPACE/tools/patch_orbslam3_trajectory_export.py" "$ORB_ROOT" --backup-dir "$WORKSPACE/backups/pre_ab_trajectory_export"
cmake --build "$ORB_ROOT/build" --target ORB_SLAM3 --parallel 1
bash "$WORKSPACE/build_slam_decxin.sh"
mkdir -p "$WORKSPACE/backups/pre_fix_launchers"
for script in start_slam_decxin.sh build_slam_decxin.sh compare_slam_decxin_bag.sh view_slam_decxin_map.sh export_slam_decxin_map.sh; do
    if [[ -f "$HOME/$script" && ! -e "$WORKSPACE/backups/pre_fix_launchers/$script" ]]; then
        cp -p "$HOME/$script" "$WORKSPACE/backups/pre_fix_launchers/$script"
    fi
    cp "$WORKSPACE/$script" "$HOME/$script"
done
bash "$HOME/start_slam_decxin.sh" --check
