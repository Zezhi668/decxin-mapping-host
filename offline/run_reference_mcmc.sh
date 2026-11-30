#!/usr/bin/env bash
# Full recording -> one frozen ORB atlas -> validated stereo seeds -> official MCMC.
set -euo pipefail
if [[ $# != 4 ]]; then
  echo 'Usage: run_reference_mcmc.sh EXPORTED_DATASET NATIVE_RUN NEW_WORK_DIR NEW_BUNDLE' >&2
  exit 2
fi
cd "$(dirname "${BASH_SOURCE[0]}")/.."
dataset="$(realpath "$1")"
native="$(realpath "$2")"
work="$(realpath -m "$3")"
bundle="$(realpath -m "$4")"
[[ ! -e "$work" && ! -e "$bundle" ]]
mkdir -p "$work/logs"
export CUDA_HOME=/usr/local/cuda-11.8 TORCH_CUDA_ARCH_LIST=8.6 MAX_JOBS=2
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
export LIBRARY_PATH="$PWD/offline/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
offline/depth-env/bin/python offline/prepare_dataset.py select "$dataset" "$native" "$work/dataset" >"$work/logs/selection.log" 2>&1
python3 offline/run_limited.py --report "$work/logs/depth-resources.json" --log "$work/logs/depth.log" -- \
  offline/depth-env/bin/python offline/infer_depth.py "$work/dataset" \
  --repo offline/sources/FoundationStereo --checkpoint offline/models/FoundationStereo/model_best_bp2.pth
offline/depth-env/bin/python offline/prepare_dataset.py finalize "$work/dataset" >"$work/logs/dataset.log" 2>&1
python3 offline/run_limited.py --report "$work/logs/training-resources.json" --log "$work/logs/training.log" -- \
  offline/mcmc-env/bin/python offline/train_mcmc.py "$work/dataset" "$work/dense" \
  --repo offline/sources/gsplat-mcmc --steps 30000 --cap 2000000
offline/mcmc-env/bin/python offline/review_offline.py "$work/dense" --resources "$work/logs/training-resources.json" \
  >"$work/logs/review.log" 2>&1
python3 package_reference.py "$native" --dataset "$dataset" --dense-run "$work/dense" \
  --vocabulary Photo-SLAM/ORB-SLAM3/Vocabulary/ORBvoc.txt --output "$bundle" >"$work/logs/package.log" 2>&1
echo "Completed reference bundle: $bundle"
