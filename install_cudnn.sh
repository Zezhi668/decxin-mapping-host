#!/usr/bin/env bash
set -euo pipefail
MAPPING_ROOT="${DECXIN_MAPPING_ROOT:-$HOME/decxin_mapping_host}"
ARCHIVE=cudnn-linux-x86_64-8.9.7.29_cuda11-archive
mkdir -p "$MAPPING_ROOT/sources" "$MAPPING_ROOT/deps/cudnn"
if [ ! -f "$MAPPING_ROOT/deps/cudnn/include/cudnn.h" ]; then
  if [ ! -f "$MAPPING_ROOT/sources/$ARCHIVE.tar.xz" ]; then
    for attempt in 1 2 3 4 5; do
      if curl --fail --location --retry 3 --continue-at - \
          "https://developer.download.nvidia.com/compute/cudnn/redist/cudnn/linux-x86_64/$ARCHIVE.tar.xz" \
          -o "$MAPPING_ROOT/sources/$ARCHIVE.tar.xz.part"; then
        break
      fi
      if [ "$attempt" -eq 5 ]; then exit 1; fi
    done
    mv "$MAPPING_ROOT/sources/$ARCHIVE.tar.xz.part" "$MAPPING_ROOT/sources/$ARCHIVE.tar.xz"
  fi
  echo "a3e2509028cecda0117ce5a0f42106346e82e86d390f4bb9475afc976c77402e  $MAPPING_ROOT/sources/$ARCHIVE.tar.xz" | sha256sum -c -
  tar -xf "$MAPPING_ROOT/sources/$ARCHIVE.tar.xz" --strip-components=1 -C "$MAPPING_ROOT/deps/cudnn"
fi
