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
    for attempt in 1 2 3 4 5; do
      if curl --fail --location --retry 3 --connect-timeout 20 --continue-at - "$source_url" -o "$target_path.part"; then
        break
      fi
      if [ "$attempt" -eq 5 ]; then return 1; fi
    done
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
bash "$MAPPING_ROOT/build_orb.sh"
bash "$MAPPING_ROOT/build_mapper.sh"
sha256sum "$MAPPING_ROOT/sources/"*.zip "$MAPPING_ROOT/sources/"*.tar.gz > "$MAPPING_ROOT/logs/download_sha256.txt"
date -u
echo 'Photo-SLAM DECXIN runner built; run a recorded-data smoke test before full mapping.'
