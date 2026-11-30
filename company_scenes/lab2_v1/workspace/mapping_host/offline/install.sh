#!/usr/bin/env bash
# Isolated trainer and stereo environments. No system or existing env mutation.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
mapping_root="$PWD"
conda_bin="${CONDA_EXE:-$HOME/miniconda3/bin/conda}"
mkdir -p sources models logs lib
# Some driver installations provide the runtime soname but no linker alias.
# Supply the alias inside this installation, without editing system libraries.
if [[ -e /lib/x86_64-linux-gnu/libcuda.so.1 && ! -e lib/libcuda.so ]]; then
  ln -s /lib/x86_64-linux-gnu/libcuda.so.1 lib/libcuda.so
fi
if [[ ! -d sources/dn-splatter ]]; then
  git clone https://github.com/maturk/dn-splatter.git sources/dn-splatter
  git -C sources/dn-splatter checkout 97588b4290128ce7ba6fdbfaac3020b42b17de4c
fi
if [[ ! -d sources/FoundationStereo ]]; then
  git clone https://github.com/NVlabs/FoundationStereo.git sources/FoundationStereo
  git -C sources/FoundationStereo checkout 6e8806816b533e4d13ddbb95ffa907b797060a62
fi
[[ "$(git -C sources/dn-splatter rev-parse HEAD)" == 97588b4290128ce7ba6fdbfaac3020b42b17de4c ]]
[[ "$(git -C sources/FoundationStereo rev-parse HEAD)" == 6e8806816b533e4d13ddbb95ffa907b797060a62 ]]
if [[ ! -x train-env/bin/python ]]; then
  "$conda_bin" create --yes --prefix "$mapping_root/train-env" python=3.10 pip
  train-env/bin/python -m pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu118
fi
if [[ ! -x depth-env/bin/python ]]; then
  "$conda_bin" create --yes --prefix "$mapping_root/depth-env" python=3.11 pip
  depth-env/bin/python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu118
fi
train-env/bin/python -m pip install -r requirements-training.txt
train-env/bin/python -m pip install --no-deps -e sources/dn-splatter -e .
train-env/bin/python patch_upstream.py sources/dn-splatter
depth-env/bin/python -m pip install 'numpy<2' timm==0.9.16 omegaconf einops huggingface-hub gdown 'opencv-python<4.12' open3d trimesh imageio scipy
train-env/bin/python -m pip freeze > logs/environment.lock.txt
depth-env/bin/python -m pip freeze > logs/depth-environment.lock.txt
depth-env/bin/python download_checkpoint.py models/FoundationStereo
if [[ ! -x view-env/bin/python ]]; then
  depth-env/bin/python -m venv --system-site-packages view-env
fi
view-env/bin/python -m pip install viser==1.1.1 plyfile
view-env/bin/python -m pip freeze > logs/viewer-environment.lock.txt
