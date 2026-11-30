#!/usr/bin/env python3
"""Extract NVIDIA TensorRT 8.6.1 packages into the isolated mapping prefix."""
import gzip
import hashlib
import os
from pathlib import Path
import subprocess
root = Path(os.environ.get('DECXIN_MAPPING_ROOT', Path.home()/'decxin_mapping_host'))
base = 'https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2004/x86_64/'
metadata = root/'sources/nvidia-packages.gz'
subprocess.run(['curl','-fL','--retry','4',base+'Packages.gz','-o',str(metadata)],check=True)
names = {'libnvinfer8','libnvinfer-dev','libnvinfer-plugin8','libnvinfer-plugin-dev','libnvinfer-headers-dev','libnvinfer-headers-plugin-dev','libnvonnxparsers8','libnvonnxparsers-dev','libnvparsers8','libnvparsers-dev'}
selected={}
for block in gzip.decompress(metadata.read_bytes()).decode().split('\n\n'):
    d=dict(line.split(': ',1) for line in block.splitlines() if ': ' in line and not line.startswith(' '))
    if d.get('Package') in names and d.get('Version') == '8.6.1.6-1+cuda11.8':
        selected[d['Package']]=d
if set(selected)!=names: raise RuntimeError('Pinned TensorRT packages missing')
prefix=root/'deps/tensorrt';prefix.mkdir(parents=True,exist_ok=True)
for name,d in selected.items():
    archive=root/'sources'/Path(d['Filename']).name
    digest=hashlib.sha256(archive.read_bytes()).hexdigest() if archive.exists() else None
    if digest!=d['SHA256']:
        subprocess.run(['curl','-fL','--retry','5','-C','-',base+d['Filename'][2:],'-o',str(archive)],check=True)
        digest=hashlib.sha256(archive.read_bytes()).hexdigest()
    if digest!=d['SHA256']: raise RuntimeError('SHA256 mismatch: '+name)
    subprocess.run(['dpkg-deb','-x',str(archive),str(prefix)],check=True)
    print(name, digest, flush=True)
(prefix/'.complete').write_text('TensorRT 8.6.1.6 CUDA 11.8, NVIDIA SHA256 verified\n')
