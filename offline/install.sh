#!/usr/bin/env bash
# Install the CPU stereo frontend, CUDA Gaussian trainer and offline inspector.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
mapping_root="$PWD"
conda_bin="${CONDA_EXE:-$HOME/miniconda3/bin/conda}"
mkdir -p sources logs lib
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-11.8}"
export PATH="$CUDA_HOME/bin:$PATH"
export LIBRARY_PATH="$mapping_root/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
# Some driver installations provide the runtime soname but no linker alias.
# Supply the alias inside this installation, without editing system libraries.
if [[ -e /lib/x86_64-linux-gnu/libcuda.so.1 && ! -e lib/libcuda.so ]]; then
  ln -s /lib/x86_64-linux-gnu/libcuda.so.1 lib/libcuda.so
fi
if [[ ! -d sources/dn-splatter ]]; then
  git clone https://github.com/maturk/dn-splatter.git sources/dn-splatter
  git -C sources/dn-splatter checkout 97588b4290128ce7ba6fdbfaac3020b42b17de4c
fi
[[ "$(git -C sources/dn-splatter rev-parse HEAD)" == 97588b4290128ce7ba6fdbfaac3020b42b17de4c ]]
if [[ ! -x train-env/bin/python ]]; then
  "$conda_bin" create --yes --prefix "$mapping_root/train-env" python=3.10 pip
fi
train-env/bin/python -m pip install torch==2.1.2+cu118 torchvision==0.16.2+cu118 --index-url https://download.pytorch.org/whl/cu118
if [[ ! -x depth-env/bin/python ]]; then
  "$conda_bin" create --yes --prefix "$mapping_root/depth-env" python=3.11 pip
fi
train-env/bin/python -m pip install -r requirements-training.txt
train-env/bin/python -m pip install --no-deps -e sources/dn-splatter -e .
train-env/bin/python patch_upstream.py sources/dn-splatter
depth-env/bin/python -m pip install numpy==1.26.4 opencv-python==4.11.0.86 scipy
# DN-Splatter constructs its LPIPS image metric even in an offline training run.
train-env/bin/python -c 'from torchvision.models import AlexNet_Weights; AlexNet_Weights.IMAGENET1K_V1.get_state_dict(progress=True, check_hash=True)'
train-env/bin/python -m pip freeze > logs/environment.lock.txt
depth-env/bin/python -m pip freeze > logs/depth-environment.lock.txt
if [[ ! -x view-env/bin/python ]]; then
  depth-env/bin/python -m venv --system-site-packages view-env
fi
view-env/bin/python -m pip install viser==1.1.1 plyfile
view-env/bin/python -m pip freeze > logs/viewer-environment.lock.txt
