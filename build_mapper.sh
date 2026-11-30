#!/usr/bin/env bash
set -euo pipefail
MAPPING_ROOT="${DECXIN_MAPPING_ROOT:-$HOME/decxin_mapping_host}"
CUDA_ROOT="${DECXIN_CUDA_ROOT:-/usr/local/cuda-11.8}"
export PATH="$CUDA_ROOT/bin:$PATH"
export LD_LIBRARY_PATH="$MAPPING_ROOT/deps/libtorch/lib:$MAPPING_ROOT/deps/cudnn/lib:$MAPPING_ROOT/deps/opencv/lib:$CUDA_ROOT/lib64:${LD_LIBRARY_PATH:-}"
cmake -S "$MAPPING_ROOT/Photo-SLAM" -B "$MAPPING_ROOT/build/Photo-SLAM" \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
  -DOpenCV_DIR="$MAPPING_ROOT/deps/opencv/lib/cmake/opencv4" \
  -DTorch_DIR="$MAPPING_ROOT/deps/libtorch/share/cmake/Torch" \
  -DCUDNN_ROOT="$MAPPING_ROOT/deps/cudnn" \
  -DCMAKE_CUDA_COMPILER="$CUDA_ROOT/bin/nvcc" -DCUDA_TOOLKIT_ROOT_DIR="$CUDA_ROOT" \
  -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build "$MAPPING_ROOT/build/Photo-SLAM" -j"${BUILD_JOBS:-2}" --target decxin_stereo_inertial decxin_refine_atlas decxin_atlas_save_regression
"$MAPPING_ROOT/Photo-SLAM/bin/decxin_atlas_save_regression"
ldd "$MAPPING_ROOT/Photo-SLAM/bin/decxin_stereo_inertial" > "$MAPPING_ROOT/logs/ldd.txt"
if grep -q 'not found' "$MAPPING_ROOT/logs/ldd.txt"; then
  cat "$MAPPING_ROOT/logs/ldd.txt"
  exit 1
fi
