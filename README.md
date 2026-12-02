# DECXIN 离线建图服务端

本项目将已标定的双目相机与 IMU 录制数据转换为 ORB 特征地图、相机轨迹和彩色点云。完整流程在 **RTX 3090 Linux 服务器**上生成可在浏览器中查看和交付的彩色参考包。已有带位姿的双目关键帧时，也可在 CPU 上生成独立的彩色点云。

由 **Zezhi668** 维护 DECXIN 集成、建图与验收流程。 [维护者 GitHub 主页](https://github.com/Zezhi668)

## 成品预览

![DECXIN 网页查看器中的 Lab2 彩色点云。绿色线条为录制相机轨迹，右侧为点云和相机查看控件。](docs/images/web-viewer.png)

Lab2 彩色参考包在 DECXIN 网页查看器中的实际截图。图中选用了 `Full 2 cm` 点云，并开启了录制相机轨迹。右侧可切换点云密度、调整点大小，并从选中的关键帧查看场景。

## 选择建图流程

两条流程都用双目深度和彩色 TSDF 融合生成点云。按手上的输入和要交付的结果选择。

| 手上的输入与目标 | 操作顺序 | 最终产物 |
| --- | --- | --- |
| 从双目惯性录制建立地图，或需要交付带 ORB Atlas 的彩色参考包 | 第 1–4 节准备录制和原生地图 → [第 5 节生成彩色参考包](#5-下载权重并生成彩色点云) → [第 6 节在浏览器检查](#6-浏览器检查与交付) | `references/company_color/`，包含彩色点云、Atlas、轨迹、标定和校验清单 |
| 已有 SI 工作站导出的带位姿双目关键帧，只需彩色点云 | 第 1 节下载项目 → [创建 Python 环境](#python-环境) → [第 7 节用 CPU 融合](#7-只用-cpu-融合已有双目关键帧) | `runs/company_cpu_cloud/`，包含可直接打开的 PCD 和 PLY 以及融合清单 |

```mermaid
flowchart TB
    subgraph rtx["RTX 彩色参考包"]
        direction TB
        recording["③ 导出双目惯性录制<br/>校正图像 · IMU · 标定"]
        native["④ ORB 建图<br/>Atlas · 稀疏点 · 关键帧轨迹"]
        reference["⑤ 束调整、双目深度与融合<br/>彩色参考包"]
        browser["⑥ 浏览器查看与交付"]
        recording --> native --> reference --> browser
    end
    subgraph cpu["CPU 独立点云"]
        direction TB
        keyframes["SI 工作站双目关键帧<br/>校正图像 · 位姿 · 有效掩膜"]
        cloud["⑦ StereoSGBM 与 TSDF 融合<br/>dense.pcd · preview.ply"]
        viewer["PCD 或 PLY 查看器"]
        keyframes --> cloud --> viewer
    end
```

## 1. 下载项目

使用已获得仓库访问权限的 GitHub 账号，点击仓库首页的 **Code → Download ZIP**，或者在服务器上配置 GitHub SSH 密钥后克隆。

```bash
git clone git@github.com:Zezhi668/decxin-mapping-host.git
cd decxin-mapping-host
```

下载后的仓库目录包含 `Photo-SLAM/`、`offline/`、`mission/`、构建脚本和压缩的 ORB 词汇表。请另行传输公司录制、设备标定和已有场景地图。依赖、模型权重及运行产物在服务器本地保存。

## 2. 准备 RTX 3090 服务器

原有环境为 **x86_64 Ubuntu 20.04、RTX 3090（24 GB）、CUDA Toolkit 11.8**，构建目标为 CUDA 计算能力 **8.6**。先安装兼容的 NVIDIA 驱动和 CUDA Toolkit，以及 Python 3.11 和 CMake 3.20 或更新版本。系统的命令行 `python3` 也需可用。首次构建和下载权重需要联网。请按录制数量和帧大小预留原始数据、校正图像、深度缓存和地图的存储空间。 [NVIDIA CUDA 11.8 Linux 安装指南](https://docs.nvidia.com/cuda/archive/11.8.0/cuda-installation-guide-linux/index.html)

运行 RTX 流程前，确认 `nvidia-smi` 能列出 GPU，且 `nvcc --version` 显示 CUDA 11.8。以下命令均从仓库根目录运行。

```bash
sudo apt update
sudo apt install build-essential cmake curl git unzip \
  libeigen3-dev libboost-all-dev libssl-dev libjsoncpp-dev \
  libopengl-dev libglfw3-dev libglm-dev

export DECXIN_MAPPING_ROOT="$PWD"
export DECXIN_CUDA_ROOT="${DECXIN_CUDA_ROOT:-/usr/local/cuda-11.8}"

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
"$DECXIN_CUDA_ROOT/bin/nvcc" --version
cmake --version
```

### Python 环境

这一步生成 `.venv/` 供点云融合、浏览器查看和部署验收使用。CPU 流程只需执行本节的 Python 环境创建命令。

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install 'numpy<2' scipy \
  'opencv-python<4.12' open3d==0.18.0 plyfile viser==1.1.1
```

如果系统 CMake 低于 3.20，可在该环境安装已用于构建验证的版本。启用后再执行后面的构建脚本。

```bash
.venv/bin/python -m pip install cmake==3.31.10
export PATH="$PWD/.venv/bin:$PATH"
cmake --version
```

## 3. 准备录制数据和标定

### RTX 建图输入

导出产物是一整个录制目录，包含逐帧校正后的左右图像、时间戳、IMU 和标定。将整个目录复制到服务器，供第 4 节建图和第 5 节深度估计使用。下文以 `datasets/company_stereo` 为例。

```text
datasets/company_stereo/
├── stereo.csv
├── imu.csv
├── orbslam3.yaml
├── source_calibration.yaml
├── export_manifest.json
├── left/                       # 已校正的左目 PNG
└── right/                      # 已校正的右目 PNG
```

- `stereo.csv` 使用 `stamp_ns,left,right,raw_stamp_ns`。左、右图像路径相对于导出目录。
- `imu.csv` 使用 `stamp_ns,gx,gy,gz,ax,ay,az`。角速度单位为 rad/s，加速度单位为 m/s²。IMU 数据需要覆盖首帧之前和末帧之后。
- 使用录制时保存的设备标定。导出过程已校正图像，并将标定的相机时间偏移应用一次。后续建图沿用导出的相机时间戳和原始 IMU 时间戳。
- 保持导出目录和处理中间目录的路径稳定。深度及融合阶段会读取清单中记录的绝对路径。

查看校正图像的外观时，可参考示例图中的前两列。 [Lab2 双目图像](docs/images/stereo-depth.png)

### 从原始 ROS 2 bag 导出

在已有 **DECXIN SI 和 ROS 2 Humble** 运行环境的采集工作站上导出，再将整个目录复制到 RTX 服务器。导出依赖该工作区的 `orb_slam3_si/scripts/bag_reader.py` 和 bag 内的 `decxin/decxin_slam.yaml`。本仓库对应的导出脚本位于 `company_scenes/lab2_v1/workspace/tools/export_decxin_photoslam.py`。

```bash
# 在公司的 DECXIN ROS 工作区执行
source /opt/ros/humble/setup.bash
python3 tools/export_decxin_photoslam.py /path/to/finalized-bag \
  --max-fps 15 \
  --output /path/to/new-stereo-export
```

第一次验证可添加 `--seconds 30`，并使用独立的输出目录。最终建图使用完整导出。

## 4. 构建并运行 ORB 双目惯性建图

建图结束后，`runs/company_native/` 保存原生地图、稀疏点及关键帧位姿。第 5 节使用这里的 Atlas 和轨迹重建稠密表面。

| 产物 | 用途 |
| --- | --- |
| `Map.osa` | 保留 ORB 描述子的原生 Atlas，可用于参考地图定位 |
| `map_*_sparse.pcd` | ORB 稀疏特征点，可在 PCD 查看器中查看 |
| `map_*_KeyFrameTrajectory.txt` | 左目相机在地图坐标系内的关键帧位置和姿态 |
| `TrackingHealth.csv`、`NativeMaps.json`、`Review.json` | 检查跟踪覆盖率、最长跟踪间隔、地图数量和 IMU 初始化 |

![Lab2 的原生 ORB 稀疏点和关键帧轨迹俯视图。](docs/images/orb-sparse-map.png)

Lab2 室内区域的平面投影。灰蓝色点是 ORB 特征点，绿色曲线是记录的相机轨迹，坐标单位为米。

构建脚本会在仓库内安装 OpenCV 4.8.0（CUDA 与 contrib）、LibTorch 2.0.1+cu118 和 cuDNN 8.9.7，同时解压 ORB 词汇表并构建 DECXIN 程序。

```bash
export DECXIN_MAPPING_ROOT="$PWD"
export DECXIN_CUDA_ROOT="${DECXIN_CUDA_ROOT:-/usr/local/cuda-11.8}"
BUILD_JOBS=2 bash build_photoslam.sh
```

使用新的输出路径运行双目惯性前端。此模式生成原生 ORB 地图和轨迹，并跳过 Gaussian 训练。该程序使用 CUDA 版 OpenCV 和 LibTorch。

```bash
mkdir -p runs
bash run_photoslam.sh datasets/company_stereo runs/company_native --frontend-only
python3 review_run.py runs/company_native
```

进入稠密重建前，在 `Review.json` 和 `NativeMaps.json` 中确认最终保留一个地图、IMU 已初始化，并检查跟踪中断和时间戳对应关系。

## 5. 下载权重并生成彩色点云

本节用第 3 节的录制导出和第 4 节的原生地图生成彩色参考包。每个阶段的文件都可以单独用来核对结果。

| 阶段 | 主要产物 | 怎么检查 |
| --- | --- | --- |
| 全局双目束调整 | `runs/company_refined/` 中的 Atlas、轨迹和 `Refinement.json` | 比较报告中的 `before_rms_px` 和 `after_rms_px`，检查优化前后的重投影误差 |
| 选择关键帧并估计深度 | `runs/company_color_work/dataset/` 中的 `selection.json`、`raw_depth/` 和 `DepthStatus.json` | 查看关键帧是否对应录制图像，以及每帧的有效深度比例 |
| 深度一致性过滤 | 同一目录中的 `depths/`、`previews/` 和 `DatasetReview.json` | 打开深度预览，确认墙面、地面等主要表面有连续深度 |
| 融合与打包 | `runs/company_color_work/dense/` 中的 XYZRGB 点云和 `Review.json`，最终参考包位于 `references/company_color/` | 在报告中查看参与融合的图像和点数，再用第 6 节的浏览器检查可见范围及孔洞 |

![同一 Lab2 关键帧的校正左目、校正右目和过滤后的深度图。](docs/images/stereo-depth.png)

深度图来自同一对校正图像的 FoundationStereo 结果。颜色表示相机到表面的距离，深色空白表示缺少有效深度或超出图示的 6 m 范围。

### 安装深度模型

本节的 GPU 深度流程使用 **FoundationStereo 研究版本**。随 Photo-SLAM 分发的 Gaussian 实现也有非商业使用条款。公司应按用途确认适用授权。 [FoundationStereo 许可证](https://github.com/NVlabs/FoundationStereo/blob/6e8806816b533e4d13ddbb95ffa907b797060a62/LICENSE) · [Photo-SLAM 中的 Gaussian 许可证](Photo-SLAM/LICENSE.md) · [NVIDIA 另行发布的 FoundationStereo 模型](https://catalog.ngc.nvidia.com/orgs/nvidia/tao/models/foundationstereo)

在许可范围内运行时，先安装 Conda。若 Conda 不在脚本默认路径 `$HOME/miniconda3/bin/conda`，请设置 `CONDA_EXE` 为实际可执行文件的绝对路径。

```bash
# 已将 conda 加入 PATH 时可运行此行
export CONDA_EXE="$(command -v conda)"
bash offline/install.sh
```

安装器会创建项目自己的 Conda 环境，获取固定版本的 FoundationStereo 源码和依赖，并下载以下文件。安装器也准备仓库保留的 DN-Splatter 实验环境。彩色点云流程无需训练 Gaussian 模型。

| 项目 | 值 |
| --- | --- |
| FoundationStereo 源码 | `6e8806816b533e4d13ddbb95ffa907b797060a62` |
| 模型权重 | `offline/models/FoundationStereo/model_best_bp2.pth` |
| 模型配置 | `offline/models/FoundationStereo/cfg.yaml` |
| 权重大小 | 3,298,527,334 字节 |

校验权重，并确认模型配置和 GPU 环境可用。

```bash
printf '%s  %s\n' \
  '60e79bde9c6a00acea551625ff814fe06e5a6806e2c0c9829baee248de87c5f1' \
  'offline/models/FoundationStereo/model_best_bp2.pth' | sha256sum -c -
test -s offline/models/FoundationStereo/cfg.yaml
offline/depth-env/bin/python -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'
```

### 生成参考包

先在新的输出目录执行全局双目束调整，再生成彩色参考包。束调整固定首个关键帧，保持双目地图的米制尺度。

```bash
vocab="$PWD/Photo-SLAM/ORB-SLAM3/Vocabulary/ORBvoc.txt"
cuda_root="${DECXIN_CUDA_ROOT:-/usr/local/cuda-11.8}"
export LD_LIBRARY_PATH="$PWD/deps/libtorch/lib:$PWD/deps/cudnn/lib:$PWD/deps/opencv/lib:$cuda_root/lib64:${LD_LIBRARY_PATH:-}"

Photo-SLAM/bin/decxin_refine_atlas "$vocab" datasets/company_stereo \
  runs/company_native runs/company_refined
python3 review_run.py runs/company_refined

bash offline/run_reference_color.sh datasets/company_stereo \
  runs/company_refined runs/company_color_work references/company_color
```

融合在原生地图坐标系内运行，默认体素为 **0.02 m**，最大深度为 **6 m**。体素大小用于控制采样密度。地理方向和物理精度需要另行测量。运行日志位于 `runs/company_color_work/logs/`。失败后可查看对应阶段的日志，并使用新的工作目录重新运行。

## 6. 浏览器检查与交付

浏览器读取第 5 节生成的 `references/company_color/`，显示页面顶部截图中的彩色点云和录制相机轨迹。交付时保留整个参考包，便于接收方核对 Atlas、轨迹和点云的身份与校验值。

| 结果 | 路径 |
| --- | --- |
| 完整 XYZRGB 点云 | `dense/point_cloud.ply`（Full 2 cm） |
| 浏览器点云 | `dense/web_4cm.ply`（默认 Balanced 4 cm）、`dense/overview_8cm.ply`（Fast 8 cm） |
| Atlas 和稀疏点 | `atlas/Map.osa`、`sparse/map.pcd` |
| 相机位姿与标定 | `poses/`、`calibration/` |
| 验收报告与校验清单 | `reports/`、`reference_bundle.json` |

在服务器上分别打开两个终端。第一个终端从仓库根目录启动本地服务并写入访问令牌。

```bash
.venv/bin/python -m mission.onboard references/company_color --no-ros
```

第二个终端从仓库根目录启动查看器。

```bash
.venv/bin/python offline/view_mission.py references/company_color \
  --mission-url http://127.0.0.1:8091 \
  --token-file references/company_color/mission/api_token --port 8090
```

在服务器浏览器打开 `http://127.0.0.1:8090`。从办公电脑查看时，在办公电脑建立 SSH 转发，再访问同一地址。

```bash
mapping_host='替换为公司的建图服务器用户名和主机名'
ssh -N -L 8090:127.0.0.1:8090 "$mapping_host"
```

页面加载后，`Inspect map` 会显示当前加载的彩色点数。勾选 `Show recorded camera path` 会显示绿色轨迹线。选择 `Recorded camera` 后点击 `View from recorded camera`，可从该关键帧观察点云表面。离线检查通过 `--no-ros` 使用录制轨迹。请在服务器上保留 `mission/api_token`，交付时传输地图和清单。

## 7. 只用 CPU 融合已有双目关键帧

已有带位姿的校正双目关键帧时，可使用 OpenCV StereoSGBM 估计视差，用 Open3D 融合点云。融合结束后，`runs/company_cpu_cloud/` 中应有三个文件。

| 产物 | 用途 |
| --- | --- |
| `dense.pcd` | 完整彩色点云，在 PCD 查看器中检查表面细节 |
| `preview.ply` | 以 0.10 m 体素降采样的彩色点云，用 PLY 查看器快速查看范围 |
| `dense_manifest.json` | 记录源 Atlas 校验值、地图坐标系、每帧有效深度像素数及点云点数 |

![CPU 融合的 Lab2 彩色点云。左图为 PLY 俯视预览，右图为 PCD 的录制相机视角。](docs/images/cpu-point-cloud.png)

左图是 `preview.ply` 的俯视图，右图是 `dense.pcd` 在录制相机视角下的表面。用 PCD 或 PLY 查看器检查覆盖范围、孔洞和几何质量。

在 SI 工作站上使用 `tools/decxin_dense_map.py export` 导出已校正的双目关键帧。导出需要原始 bag、最终每图关键帧轨迹和对应的 Atlas。将整个关键帧目录复制到服务器，其中包含 `manifest.json`、`left/`、`right/`、`left_valid.png` 和 `right_valid.png`。这里的 `manifest.json` 记录了每对图像的相机位姿及源 Atlas 的校验值。

用第 2 节创建的 Python 环境运行融合。

```bash
.venv/bin/python company_scenes/lab2_v1/workspace/tools/decxin_dense_map.py \
  fuse /path/to/rectified-keyframes --output runs/company_cpu_cloud
```

## 8. 部署验收

下面的测试用合成数据检查几何、点云融合、配准、参考包校验及本地任务接口。通过时终端末尾应显示 `OK`。任务接口测试会监听本地回环端口。

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 PYTHONPATH=.:offline \
  .venv/bin/python -m unittest test_registration mission.test_mission \
  offline/test_geometry.py offline/test_color_fusion.py offline/test_packaging.py
```

首次验收 RTX 流程时，再用一段短录制检查驱动、CUDA 建图、深度推理和地图浏览。通过后处理完整录制。

## 致谢

感谢以下项目的作者和维护者。DECXIN 专用集成由 **Zezhi668** 维护，上游代码保留原作者署名、许可证与版权声明。使用的版本和本地改动记录在 [UPSTREAM.json](UPSTREAM.json) 和 [offline/UPSTREAM.json](offline/UPSTREAM.json)。

- **ORB-SLAM3** 提供双目惯性定位与建图。感谢 Carlos Campos、Richard Elvira、Juan J. Gómez Rodríguez、José M. M. Montiel、Juan D. Tardós、Raúl Mur-Artal 和 UZ-SLAMLab 团队。 [ORB-SLAM3](https://github.com/UZ-SLAMLab/ORB_SLAM3)
- **Photo-SLAM** 提供建图框架。感谢 Huajian Huang、Longwei Li、Hui Cheng 和 Sai-Kit Yeung。 [Photo-SLAM](https://github.com/HuajianUP/Photo-SLAM)
- **FoundationStereo** 提供双目深度估计。感谢 Bowen Wen、Matthew Trepte、Joseph Aribido、Jan Kautz、Orazio Gallo 和 Stan Birchfield。 [FoundationStereo](https://github.com/NVlabs/FoundationStereo)
- **Open3D、OpenCV 和 Viser** 提供点云融合、图像处理和浏览器查看。感谢 Qian-Yi Zhou、Jaesik Park、Vladlen Koltun、Brent Yi 和各项目贡献者。 [Open3D](https://github.com/isl-org/Open3D) · [OpenCV](https://github.com/opencv/opencv) · [Viser](https://github.com/viser-project/viser)
- **3D Gaussian Splatting、DN-Splatter 和 DiskChunGS** 为保留的高斯建图实验提供方法与代码。感谢 Bernhard Kerbl、Georgios Kopanas、Thomas Leimkühler、George Drettakis、Matias Turkulainen、Casimir Feldmann 及其合作者。 [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting) · [DN-Splatter](https://github.com/maturk/dn-splatter) · [DiskChunGS](https://github.com/leggedrobotics/DiskChunGS)
- 同时感谢 DBoW2、g2o、Sophus、Kalibr、OKVIS2-X、Nerfstudio、gsplat、PyTorch 和 ROS 2 团队，以及提供 LSM6DSV 参考驱动的 STMicroelectronics。
