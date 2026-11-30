#!/usr/bin/env bash
# Run on the RTX host. All downloads/builds/installations stay in this prefix.
set -euo pipefail
MAPPING_ROOT="${DECXIN_MAPPING_ROOT:-$HOME/decxin_mapping_host}"
CUDA_ROOT="${DECXIN_CUDA_ROOT:-/usr/local/cuda-11.8}"
BUILD_JOBS="${BUILD_JOBS:-2}"
export PATH="$CUDA_ROOT/bin:$PATH"
export LD_LIBRARY_PATH="$MAPPING_ROOT/deps/libtorch/lib:$MAPPING_ROOT/deps/opencv/lib:$CUDA_ROOT/lib64:${LD_LIBRARY_PATH:-}"
mkdir -p "$MAPPING_ROOT/sources" "$MAPPING_ROOT/deps" "$MAPPING_ROOT/logs"
exec > >(tee -a "$MAPPING_ROOT/logs/build.log") 2>&1
date -u
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
nvcc --version
test "$(uname -m)" = x86_64
test -f "$MAPPING_ROOT/Photo-SLAM/CMakeLists.txt"
download() {
  local source_url="$1" target_path="$2"
  if [ ! -s "$target_path" ]; then
    curl --fail --location --retry 3 --connect-timeout 20 --continue-at - "$source_url" -o "$target_path.part"
    mv "$target_path.part" "$target_path"
  fi
}
download 'https://download.pytorch.org/libtorch/cu118/libtorch-cxx11-abi-shared-with-deps-2.0.1%2Bcu118.zip' "$MAPPING_ROOT/sources/libtorch-cu118.zip" > "$MAPPING_ROOT/logs/libtorch_download.log" 2>&1 &
TORCH_DOWNLOAD_PID=$!
download 'https://codeload.github.com/opencv/opencv/tar.gz/refs/tags/4.8.0' "$MAPPING_ROOT/sources/opencv-4.8.0.tar.gz"
download 'https://codeload.github.com/opencv/opencv_contrib/tar.gz/refs/tags/4.8.0' "$MAPPING_ROOT/sources/opencv_contrib-4.8.0.tar.gz"
if [ ! -d "$MAPPING_ROOT/sources/opencv-4.8.0" ]; then
  tar -xf "$MAPPING_ROOT/sources/opencv-4.8.0.tar.gz" -C "$MAPPING_ROOT/sources"
fi
if [ ! -d "$MAPPING_ROOT/sources/opencv_contrib-4.8.0" ]; then
  tar -xf "$MAPPING_ROOT/sources/opencv_contrib-4.8.0.tar.gz" -C "$MAPPING_ROOT/sources"
fi
cmake -S "$MAPPING_ROOT/sources/opencv-4.8.0" -B "$MAPPING_ROOT/build/opencv" \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
  -DCMAKE_INSTALL_PREFIX="$MAPPING_ROOT/deps/opencv" \
  -DOPENCV_EXTRA_MODULES_PATH="$MAPPING_ROOT/sources/opencv_contrib-4.8.0/modules" \
  -DBUILD_LIST=core,imgproc,imgcodecs,highgui,videoio,features2d,calib3d,cudaarithm,cudafilters,cudaimgproc,cudastereo,cudawarping,cudev \
  -DWITH_CUDA=ON -DCUDA_TOOLKIT_ROOT_DIR="$CUDA_ROOT" -DCUDA_ARCH_BIN=8.6 -DCUDA_ARCH_PTX= \
  -DWITH_CUDNN=OFF -DWITH_NVCUVID=OFF -DWITH_NVCUVENC=OFF \
  -DWITH_GTK=OFF -DWITH_QT=OFF -DBUILD_TESTS=OFF -DBUILD_PERF_TESTS=OFF \
  -DBUILD_EXAMPLES=OFF -DBUILD_opencv_python2=OFF -DBUILD_opencv_python3=OFF
cmake --build "$MAPPING_ROOT/build/opencv" -j"$BUILD_JOBS"
cmake --install "$MAPPING_ROOT/build/opencv"
wait "$TORCH_DOWNLOAD_PID"
if [ ! -f "$MAPPING_ROOT/deps/libtorch/share/cmake/Torch/TorchConfig.cmake" ]; then
  unzip -q "$MAPPING_ROOT/sources/libtorch-cu118.zip" -d "$MAPPING_ROOT/deps"
fi
bash "$MAPPING_ROOT/install_cudnn.sh"
OPENCV_CONFIG="$MAPPING_ROOT/deps/opencv/lib/cmake/opencv4"
for dependency in DBoW2 g2o Sophus; do
  cmake -S "$MAPPING_ROOT/Photo-SLAM/ORB-SLAM3/Thirdparty/$dependency" \
    -B "$MAPPING_ROOT/build/$dependency" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_POLICY_VERSION_MINIMUM=3.5 -DOpenCV_DIR="$OPENCV_CONFIG"
  cmake --build "$MAPPING_ROOT/build/$dependency" -j"$BUILD_JOBS"
done
if [ ! -s "$MAPPING_ROOT/Photo-SLAM/ORB-SLAM3/Vocabulary/ORBvoc.txt" ]; then
  tar -xf "$MAPPING_ROOT/Photo-SLAM/ORB-SLAM3/Vocabulary/ORBvoc.txt.tar.gz" \
    -C "$MAPPING_ROOT/Photo-SLAM/ORB-SLAM3/Vocabulary"
fi
cmake -S "$MAPPING_ROOT/Photo-SLAM/ORB-SLAM3" -B "$MAPPING_ROOT/build/ORB-SLAM3" \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_POLICY_VERSION_MINIMUM=3.5 -DOpenCV_DIR="$OPENCV_CONFIG"
cmake --build "$MAPPING_ROOT/build/ORB-SLAM3" -j"$BUILD_JOBS"
cmake -S "$MAPPING_ROOT/Photo-SLAM" -B "$MAPPING_ROOT/build/Photo-SLAM" \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
  -DOpenCV_DIR="$OPENCV_CONFIG" -DTorch_DIR="$MAPPING_ROOT/deps/libtorch/share/cmake/Torch" \
  -DCUDNN_ROOT="$MAPPING_ROOT/deps/cudnn" \
  -DCMAKE_CUDA_COMPILER="$CUDA_ROOT/bin/nvcc" -DCUDA_TOOLKIT_ROOT_DIR="$CUDA_ROOT" \
  -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build "$MAPPING_ROOT/build/Photo-SLAM" -j"$BUILD_JOBS" --target decxin_stereo_inertial
ldd "$MAPPING_ROOT/Photo-SLAM/bin/decxin_stereo_inertial" > "$MAPPING_ROOT/logs/ldd.txt"
if grep -q 'not found' "$MAPPING_ROOT/logs/ldd.txt"; then
  cat "$MAPPING_ROOT/logs/ldd.txt"
  exit 1
fi
sha256sum "$MAPPING_ROOT/sources/"*.zip "$MAPPING_ROOT/sources/"*.tar.gz > "$MAPPING_ROOT/logs/download_sha256.txt"
date -u
echo 'Photo-SLAM DECXIN runner built; run a recorded-data smoke test before full mapping.'
