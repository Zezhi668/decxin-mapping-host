#!/usr/bin/env bash
set -euo pipefail
MAPPING_ROOT="${DECXIN_MAPPING_ROOT:-$HOME/decxin_mapping_host}"
BUILD_JOBS="${BUILD_JOBS:-2}"
OPENCV_CONFIG="$MAPPING_ROOT/deps/opencv/lib/cmake/opencv4"
for dependency in DBoW2 g2o Sophus; do
  cmake -S "$MAPPING_ROOT/Photo-SLAM/ORB-SLAM3/Thirdparty/$dependency" \
    -B "$MAPPING_ROOT/build/$dependency" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_POLICY_VERSION_MINIMUM=3.5 -DOpenCV_DIR="$OPENCV_CONFIG" \
    -DBUILD_TESTS=OFF -DBUILD_EXAMPLES=OFF
  cmake --build "$MAPPING_ROOT/build/$dependency" -j"$BUILD_JOBS"
done
if [ ! -s "$MAPPING_ROOT/Photo-SLAM/ORB-SLAM3/Vocabulary/ORBvoc.txt" ]; then
  tar -xf "$MAPPING_ROOT/Photo-SLAM/ORB-SLAM3/Vocabulary/ORBvoc.txt.tar.gz" \
    -C "$MAPPING_ROOT/Photo-SLAM/ORB-SLAM3/Vocabulary"
fi
cmake -S "$MAPPING_ROOT/Photo-SLAM/ORB-SLAM3" -B "$MAPPING_ROOT/build/ORB-SLAM3" \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_POLICY_VERSION_MINIMUM=3.5 -DOpenCV_DIR="$OPENCV_CONFIG"
cmake --build "$MAPPING_ROOT/build/ORB-SLAM3" -j"$BUILD_JOBS"
