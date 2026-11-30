#!/usr/bin/env bash
# Standalone VI-only OKVIS2-X build. No system packages or driver changes.
set -euo pipefail
prefix="${DECXIN_MAPPING_ROOT:-$HOME/decxin_mapping_host}"
src="$prefix/sources"
deps="$prefix/deps/okvis"
mkdir -p "$deps" "$prefix/logs"
if [[ ! -d "$src/glog" ]]; then
  git clone --depth 1 --branch v0.6.0 https://github.com/google/glog.git "$src/glog"
fi
if [[ ! -d "$src/geographiclib" ]]; then
  git clone --depth 1 --branch v1.52 https://github.com/geographiclib/geographiclib.git "$src/geographiclib"
fi
cmake -S "$src/glog" -B "$src/glog/build-decxin" -DCMAKE_BUILD_TYPE=Release -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
  -DCMAKE_INSTALL_PREFIX="$deps" -DBUILD_TESTING=OFF -DWITH_GFLAGS=OFF -DWITH_GTEST=OFF
cmake --build "$src/glog/build-decxin" -j2
cmake --install "$src/glog/build-decxin"
cmake -S "$src/geographiclib" -B "$src/geographiclib/build-decxin" -DCMAKE_BUILD_TYPE=Release -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
  -DCMAKE_INSTALL_PREFIX="$deps" -DGEOGRAPHICLIB_DOCUMENTATION=OFF
cmake --build "$src/geographiclib/build-decxin" -j2
cmake --install "$src/geographiclib/build-decxin"
cmake -S "$src/OKVIS2-X" -B "$src/OKVIS2-X/build-decxin" -DCMAKE_BUILD_TYPE=Release -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
  -DCMAKE_PREFIX_PATH="$deps" -DCMAKE_INSTALL_PREFIX="$deps" \
  -DBUILD_ROS2=OFF -DHAVE_LIBREALSENSE=OFF -DUSE_NN=OFF -DUSE_GPU=OFF \
  -DBUILD_TESTS=OFF -DBUILD_APPS=ON -DUSE_COLIDMAP=OFF -DGFLAGS=OFF -DUSE_CUDA=OFF
cmake --build "$src/OKVIS2-X/build-decxin" --target okvis_app_synchronous -j2
