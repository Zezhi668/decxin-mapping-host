#!/usr/bin/env python3
"""Configure the isolated DiskChunGS copy for native offline DECXIN use."""
import os
from pathlib import Path
root=Path(os.environ.get('DECXIN_MAPPING_ROOT',Path.home()/'decxin_mapping_host'))
repo=root/'DiskChunGS'
def edit(path,old,new):
    p=repo/path;s=p.read_text()
    if new in s:return
    if old not in s:raise RuntimeError('Expected upstream text missing: '+str(path))
    p.write_text(s.replace(old,new))
edit(Path('CMakeLists.txt'),'set(OpenCV_DIR "/workspace/third_party/install/opencv/lib/cmake/opencv4")','# OpenCV_DIR supplied by the isolated build script.')
edit(Path('include/gaussian_mapper.h'),'"/workspace/repo/models/"','"'+str(repo/'models')+'/"')
edit(Path('include/depth/stereo_depth.h'),'"/workspace/repo/models/"','"'+str(repo/'models')+'/"')
# Resolve isolated TensorRT libraries for the upstream name-based link list.
edit(Path('CMakeLists.txt'),'if(NOT TENSORRT_FOUND)', 'get_filename_component(DECXIN_TRT_LIBDIR "${TENSORRT_LIBRARY_INFER}" DIRECTORY)\nlink_directories("${DECXIN_TRT_LIBDIR}")\nif(NOT TENSORRT_FOUND)')
# Rectified stereo has one calibrated pinhole object, no camera2 object.
edit(Path('src/mapper/mapper_initialization.cpp'),'vpCameras.push_back(orb_settings->camera2());','if (orb_settings->camera2()) vpCameras.push_back(orb_settings->camera2());')
# XFeat resolves relative to its source tree in some builds. Make this explicit.
edit(Path('third_party/xfeat_cpp/src/XFeat.cc'),'weights = "weights/xfeat.pt";','weights = "'+str(repo/'third_party/xfeat_cpp/weights/xfeat.pt')+'";')
p=repo/'CMakeLists.txt';s=p.read_text()
if 'add_executable(decxin_diskchungs ' not in s:
    s+='\nadd_executable(decxin_diskchungs ../decxin_diskchungs.cpp)\ntarget_link_libraries(decxin_diskchungs gaussian_mapper)\n'
    p.write_text(s)
# Torch 2.0/2.1 use string optimizer-state keys; newer Torch uses pointers.
# Select the actual map key type, preserving the runtime's own key encoding.
helper=repo/'include/utils/decxin_optimizer_key.h'
helper.write_text('''#pragma once
#include <torch/torch.h>
#include <type_traits>
#include <utility>
namespace decxin {
using OptimizerKey = typename std::decay_t<decltype(std::declval<torch::optim::Optimizer&>().state())>::key_type;
template<class Key> Key optimizerKeyAs(const torch::Tensor& param) {
    if constexpr(std::is_same_v<Key,std::string>) return c10::guts::to_string(param.unsafeGetTensorImpl());
    else return param.unsafeGetTensorImpl();
}
}
inline auto decxinOptimizerKey(const torch::Tensor& param) {
    return decxin::optimizerKeyAs<decxin::OptimizerKey>(param);
}
''')
import re
for relative in ['src/model/model_optimization.cpp','src/model/model_storage.cpp','src/model/model_pruning.cpp','third_party/gaussian_splatting/src/model/gaussian_model_base.cpp']:
    p=repo/relative;s=p.read_text()
    if 'decxinOptimizerKey(' not in s:
        s=re.sub(r'(\b\w+)\.unsafeGetTensorImpl\(\)',r'decxinOptimizerKey(\1)',s)
        s='#include "utils/decxin_optimizer_key.h"\n'+s
        p.write_text(s)
# On this ABI int64_t is long; explicit width avoids older Scalar overload
# ambiguity for long long chunk multipliers, with identical 63-bit packing.
edit(Path('include/chunk_types.h'),'x * (1LL << 42) + y * (1LL << 21) + z','x * (int64_t{1} << 42) + y * (int64_t{1} << 21) + z')
