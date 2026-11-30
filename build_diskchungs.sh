#!/usr/bin/env bash
set -euo pipefail
MAPPING_ROOT="${DECXIN_MAPPING_ROOT:-$HOME/decxin_mapping_host}"
CUDA_ROOT="${DECXIN_CUDA_ROOT:-/usr/local/cuda-11.8}"
BUILD_JOBS="${BUILD_JOBS:-2}"
export PATH="$CUDA_ROOT/bin:$PATH"
TRT_ROOT="$MAPPING_ROOT/deps/tensorrt/usr"
export LD_LIBRARY_PATH="$TRT_ROOT/lib/x86_64-linux-gnu:$MAPPING_ROOT/deps/libtorch/lib:$MAPPING_ROOT/deps/cudnn/lib:$MAPPING_ROOT/deps/opencv/lib:$CUDA_ROOT/lib64:${LD_LIBRARY_PATH:-}"
python3 "$MAPPING_ROOT/prepare_diskchungs.py"
NATIVE_ROOT="$MAPPING_ROOT/DiskChunGS/third_party/ORB-SLAM3"
for dependency in DBoW2 g2o Sophus; do
  cmake -S "$NATIVE_ROOT/Thirdparty/$dependency" -B "$MAPPING_ROOT/build/Disk-$dependency" \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
    -DOpenCV_DIR="$MAPPING_ROOT/deps/opencv/lib/cmake/opencv4" -DBUILD_TESTS=OFF -DBUILD_EXAMPLES=OFF
  cmake --build "$MAPPING_ROOT/build/Disk-$dependency" -j"$BUILD_JOBS"
done
cmake -S "$NATIVE_ROOT" -B "$MAPPING_ROOT/build/Disk-ORB-SLAM3" \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
  -DOpenCV_DIR="$MAPPING_ROOT/deps/opencv/lib/cmake/opencv4"
cmake --build "$MAPPING_ROOT/build/Disk-ORB-SLAM3" -j"$BUILD_JOBS"
# TensorRT packages can download while the independent native frontend builds.
while [ ! -f "$MAPPING_ROOT/deps/tensorrt/.complete" ]; do
  if ! pgrep -u "$(id -u)" -f '^python3 install_tensorrt.py$' > /dev/null; then
    echo 'TensorRT installation incomplete; see logs/tensorrt_install.log' >&2; exit 1
  fi
  sleep 5
done
cmake -S "$MAPPING_ROOT/DiskChunGS" -B "$MAPPING_ROOT/build/DiskChunGS" \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
  -DOpenCV_DIR="$MAPPING_ROOT/deps/opencv/lib/cmake/opencv4" \
  -DTorch_DIR="$MAPPING_ROOT/deps/libtorch/share/cmake/Torch" \
  -DCUDNN_ROOT="$MAPPING_ROOT/deps/cudnn" \
  -DCMAKE_CUDA_COMPILER="$CUDA_ROOT/bin/nvcc" -DCUDA_TOOLKIT_ROOT_DIR="$CUDA_ROOT" \
  -DTENSORRT_INCLUDE_DIR="$TRT_ROOT/include/x86_64-linux-gnu" \
  -DTENSORRT_LIBRARY_INFER="$TRT_ROOT/lib/x86_64-linux-gnu/libnvinfer.so" \
  -DCMAKE_LIBRARY_PATH="$TRT_ROOT/lib/x86_64-linux-gnu" \
  -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build "$MAPPING_ROOT/build/DiskChunGS" -j"$BUILD_JOBS" --target decxin_diskchungs
ldd "$MAPPING_ROOT/DiskChunGS/bin/decxin_diskchungs" > "$MAPPING_ROOT/logs/diskchungs_ldd.txt"
if grep -q 'not found' "$MAPPING_ROOT/logs/diskchungs_ldd.txt"; then cat "$MAPPING_ROOT/logs/diskchungs_ldd.txt"; exit 1; fi
