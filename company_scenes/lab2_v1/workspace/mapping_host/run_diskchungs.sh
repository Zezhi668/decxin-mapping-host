#!/usr/bin/env bash
set -euo pipefail
MAPPING_ROOT="${DECXIN_MAPPING_ROOT:-$HOME/decxin_mapping_host}"
CUDA_ROOT="${DECXIN_CUDA_ROOT:-/usr/local/cuda-11.8}"
if [ "$#" -ne 3 ]; then echo 'Usage: run_diskchungs.sh DATASET FINAL_ORB_RUN NEW_OUTPUT' >&2; exit 2; fi
export LD_LIBRARY_PATH="$MAPPING_ROOT/deps/tensorrt/usr/lib/x86_64-linux-gnu:$MAPPING_ROOT/deps/libtorch/lib:$MAPPING_ROOT/deps/cudnn/lib:$MAPPING_ROOT/deps/opencv/lib:$CUDA_ROOT/lib64:${LD_LIBRARY_PATH:-}"
exec "$MAPPING_ROOT/DiskChunGS/bin/decxin_diskchungs" "$1" "$2" "$MAPPING_ROOT/decxin_diskchungs.yaml" "$3"
