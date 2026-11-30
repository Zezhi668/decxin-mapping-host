#!/usr/bin/env bash
# Add an isolated pinned MCMC renderer/trainer to the existing offline install.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
offline_root="$PWD"
conda_bin="${CONDA_EXE:-$HOME/miniconda3/bin/conda}"
mkdir -p sources logs
if [[ ! -d sources/gsplat-mcmc ]]; then
  git clone --branch v1.4.0 --depth 1 https://github.com/nerfstudio-project/gsplat.git sources/gsplat-mcmc
fi
[[ "$(git -C sources/gsplat-mcmc rev-parse HEAD)" == 4d3a3b69db4de0326f983ccf7b7b255271a17b01 ]]
if [[ ! -x mcmc-env/bin/python ]]; then
  "$conda_bin" create --yes --prefix "$offline_root/mcmc-env" --clone "$offline_root/train-env"
fi
mcmc-env/bin/python -m pip uninstall --yes nerfstudio dn-splatter decxin-offline-mapping omnidata-tools
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-11.8}" TORCH_CUDA_ARCH_LIST=8.6 MAX_JOBS=2
mcmc-env/bin/python -m pip install --no-build-isolation --no-deps --upgrade \
  -e "$offline_root/sources/gsplat-mcmc"
mcmc-env/bin/python -m pip install viser==1.1.1 nerfview==0.1.3
mcmc-env/bin/python -m pip install tensorly
mcmc-env/bin/python -m pip install --no-build-isolation \
  git+https://github.com/rahul-goel/fused-ssim@1272e21a282342e89537159e4bad508b19b34157
mcmc-env/bin/python -m pip freeze > logs/mcmc-environment.lock.txt
mcmc-env/bin/python -c 'import gsplat; assert gsplat.__version__ == "1.4.0"'
