#!/usr/bin/env bash
set -euo pipefail
MAPPING_ROOT="${DECXIN_MAPPING_ROOT:-$HOME/decxin_mapping_host}"
CUDA_ROOT="${DECXIN_CUDA_ROOT:-/usr/local/cuda-11.8}"
if [ "$#" -lt 2 ] || [ "$#" -gt 4 ]; then
  echo 'Usage: run_photoslam.sh EXPORTED_DATASET NEW_OUTPUT [--frontend-only] [--stereo-only]' >&2
  exit 2
fi
export LD_LIBRARY_PATH="$MAPPING_ROOT/deps/libtorch/lib:$MAPPING_ROOT/deps/cudnn/lib:$MAPPING_ROOT/deps/opencv/lib:$CUDA_ROOT/lib64:${LD_LIBRARY_PATH:-}"
exec "$MAPPING_ROOT/Photo-SLAM/bin/decxin_stereo_inertial" \
  "$MAPPING_ROOT/Photo-SLAM/ORB-SLAM3/Vocabulary/ORBvoc.txt" "$1" \
  "$MAPPING_ROOT/decxin_gaussian.yaml" "$2" "${@:3}"
