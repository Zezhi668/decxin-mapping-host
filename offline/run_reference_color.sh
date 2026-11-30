#!/usr/bin/env bash
# Full frozen ORB reference -> validated stereo depth -> colored TSDF surface.
set -euo pipefail
if [[ $# -lt 4 || $# -gt 5 ]]; then
  echo 'Usage: run_reference_color.sh EXPORTED_DATASET NATIVE_RUN NEW_WORK_DIR NEW_BUNDLE [EXISTING_EXPOSURE_DEPTH_DATASET]' >&2
  exit 2
fi
cd "$(dirname "${BASH_SOURCE[0]}")/.."
dataset="$(realpath "$1")"
native="$(realpath "$2")"
work="$(realpath -m "$3")"
bundle="$(realpath -m "$4")"
reuse=()
if [[ $# == 5 ]]; then
  reuse=(--reuse-exposure-depth "$(realpath "$5")")
fi
[[ ! -e "$work" && ! -e "$bundle" ]]
mkdir -p "$work/logs"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
offline/depth-env/bin/python offline/prepare_dataset.py select "$dataset" "$native" "$work/dataset" >"$work/logs/selection.log" 2>&1
python3 offline/run_limited.py --report "$work/logs/depth-resources.json" --log "$work/logs/depth.log" -- \
  offline/depth-env/bin/python offline/infer_depth.py "$work/dataset" \
  --repo offline/sources/FoundationStereo --checkpoint offline/models/FoundationStereo/model_best_bp2.pth "${reuse[@]}"
offline/depth-env/bin/python offline/prepare_dataset.py finalize "$work/dataset" >"$work/logs/dataset.log" 2>&1
python3 offline/run_limited.py --report "$work/logs/fusion-resources.json" --log "$work/logs/fusion.log" -- \
  offline/depth-env/bin/python offline/fuse_color_cloud.py "$work/dataset" "$work/dense" --voxel .02 --max-depth 6
python3 package_color_reference.py "$work/dense" --resources "$work/logs/fusion-resources.json" \
  --vocabulary Photo-SLAM/ORB-SLAM3/Vocabulary/ORBvoc.txt --output "$bundle" >"$work/logs/package.log" 2>&1
echo "Completed colored reference bundle: $bundle"
