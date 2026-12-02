#!/usr/bin/env bash
# Usage: bash run_pipeline.sh EXPORTED_DATASET NATIVE_ORB_RUN NEW_EXPERIMENT [--smoke|--constrained]
set -euo pipefail
if (( $# < 3 || $# > 4 )); then
  echo 'Usage: run_pipeline.sh EXPORTED_DATASET NATIVE_ORB_RUN NEW_EXPERIMENT [--smoke|--constrained]' >&2
  exit 2
fi
dataset="$(realpath "$1")"
native="$(realpath "$2")"
experiment="$(realpath -m "$3")"
cd "$(dirname "${BASH_SOURCE[0]}")"
mapping_root="$PWD"
selection=()
steps=30000
profile=quality
if [[ "${4:-}" == --smoke ]]; then
  selection=(--end-seconds 40 --max-keyframes 64)
  steps=3000
  profile=balanced
elif [[ "${4:-}" == --constrained ]]; then
  profile=constrained
elif (( $# == 4 )); then
  echo 'Unknown option' >&2
  exit 2
fi
mkdir -p "$(dirname "$experiment")"
if ! mkdir "$experiment"; then
  echo 'Could not create the new experiment directory.' >&2
  exit 2
fi
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-11.8}"
export PATH="$CUDA_HOME/bin:$mapping_root/train-env/bin:$PATH"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.6}"
export MAX_JOBS="${MAX_JOBS:-2}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export LIBRARY_PATH="$mapping_root/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
mkdir -p "$experiment/logs"
depth-env/bin/python prepare_dataset.py select "$dataset" "$native" "$experiment/dataset" "${selection[@]}"
depth-env/bin/python run_limited.py --report "$experiment/logs/depth-resources.json" \
  --log "$experiment/logs/depth.log" -- depth-env/bin/python infer_sgbm.py "$experiment/dataset"
train-env/bin/python prepare_dataset.py finalize "$experiment/dataset"
train-env/bin/python run_limited.py --report "$experiment/logs/training-resources.json" \
  --log "$experiment/logs/training.log" -- train-env/bin/python train_offline.py \
  "$experiment/dataset" "$experiment/model" --steps "$steps" --profile "$profile"
train-env/bin/python review_offline.py "$experiment/model" --resources "$experiment/logs/training-resources.json"
echo "Completed: $experiment/model/point_cloud.ply"
echo "Review: $experiment/model/Review.json"
