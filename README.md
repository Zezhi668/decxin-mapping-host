# DECXIN 离线建图服务端

在公司的 **RTX 3090 Linux 服务器**上，将已标定的双目相机与 IMU 录制数据转换为 ORB 特征地图、相机轨迹和彩色点云。典型流程为 **录制数据导出 → 双目惯性建图 → 双目深度估计 → TSDF 彩色融合 → 检查并交付地图**。服务器读取事先导出的数据，建图时无需连接相机或 Orange Pi。

由 **Zezhi668** 维护 DECXIN 集成、建图与验收流程。 [维护者 GitHub 主页](https://github.com/Zezhi668)

## 1. 下载项目

使用已获得仓库访问权限的 GitHub 账号，点击仓库首页的 **Code → Download ZIP**，或者在服务器上配置 GitHub SSH 密钥后克隆。

```bash
git clone git@github.com:Zezhi668/decxin-mapping-host.git
cd decxin-mapping-host
```

仓库包含源代码、构建脚本、适配过的 Photo-SLAM 源码和压缩的 ORB 词汇表。请另行传输公司录制、设备标定和已有场景地图。依赖、模型权重及运行产物在服务器本地保存。

## 2. 准备 RTX 3090 服务器

原有环境为 **x86_64 Ubuntu 20.04、RTX 3090（24 GB）、CUDA Toolkit 11.8**，构建目标为 CUDA 计算能力 **8.6**。先安装兼容的 NVIDIA 驱动和 CUDA Toolkit，以及 Python 3.11 和 CMake 3.20 或更新版本。系统的命令行 `python3` 也需可用。首次构建和下载权重需要联网。请按录制数量和帧大小预留原始数据、校正图像、深度缓存和地图的存储空间。 [NVIDIA CUDA 11.8 Linux 安装指南](https://docs.nvidia.com/cuda/archive/11.8.0/cuda-installation-guide-linux/index.html)

以下命令均从仓库根目录运行。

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

创建独立的 Python 环境，用于点云、验收测试和浏览器查看。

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

从采集端复制**完整的双目惯性导出目录**到服务器。下文以 `datasets/company_stereo` 为例。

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

检查 `runs/company_native/Review.json`、`TrackingHealth.csv` 和 `NativeMaps.json`。进入稠密重建前，确认最终只有一个保留的地图、IMU 已初始化，并检查跟踪中断和时间戳对应关系。原生结果包括：

| 文件 | 内容 |
| --- | --- |
| `Map.osa` | 保留 ORB 描述子的原生 Atlas |
| `map_*_sparse.pcd` | ORB 稀疏地图点 |
| `map_*_KeyFrameTrajectory.txt` | 左目光学相机在地图坐标系中的关键帧位姿 |
| `Review.json` | 跟踪覆盖率、最长跟踪间隔、地图数量及输出检查 |

## 5. 下载权重并生成彩色点云

本节的 GPU 深度流程使用 **FoundationStereo 研究版本**。随 Photo-SLAM 分发的 Gaussian 实现也有非商业使用条款。公司应按用途确认适用授权。若需要使用 OpenCV 和 Open3D 处理已有关键帧，可直接使用第 7 节。 [FoundationStereo 许可证](https://github.com/NVlabs/FoundationStereo/blob/6e8806816b533e4d13ddbb95ffa907b797060a62/LICENSE) · [Photo-SLAM 中的 Gaussian 许可证](Photo-SLAM/LICENSE.md) · [NVIDIA 另行发布的 FoundationStereo 模型](https://catalog.ngc.nvidia.com/orgs/nvidia/tao/models/foundationstereo)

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

依赖和权重准备好后，先在新的输出目录执行全局双目束调整，再生成彩色参考地图。这里的束调整固定首个关键帧，保持双目地图的米制尺度。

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

全量流程保留原生地图坐标，按校正后的双目图像计算深度，对深度进行一致性过滤，再进行彩色 TSDF 融合。默认体素为 **0.02 m**，最大深度为 **6 m**。体素大小用于控制采样密度。地理方向和物理精度需要另行测量。运行日志位于 `runs/company_color_work/logs/`。失败后可查看对应阶段的日志，并使用新的工作目录重新运行。

## 6. 浏览器检查与交付

彩色参考包位于 `references/company_color/`。保留整个目录，便于接收方核对 Atlas、轨迹和点云的身份与校验值。

| 结果 | 路径 |
| --- | --- |
| 完整 XYZRGB 点云 | `dense/point_cloud.ply` |
| 浏览器点云 | `dense/web_4cm.ply`、`dense/overview_8cm.ply` |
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

浏览器可以显示彩色点云和已记录的相机轨迹。`--no-ros` 用于离线检查地图，界面中的相机轨迹来自录制数据。请将运行时令牌保留在服务器，交付地图时传输地图及其清单即可。

## 7. 只用 CPU 融合已有双目关键帧

如果 SI 工作站已导出带相机位姿的校正关键帧，可在服务器上使用 OpenCV StereoSGBM 计算视差，再用 Open3D 融合彩色点云。此流程不需要下载深度模型权重。输入应包含 `manifest.json`、`left/`、`right/`、`left_valid.png` 和 `right_valid.png`。导出时使用 SI 工作站上的 `tools/decxin_dense_map.py export`、最终每图关键帧轨迹和对应的 Atlas。

```bash
.venv/bin/python company_scenes/lab2_v1/workspace/tools/decxin_dense_map.py \
  fuse /path/to/rectified-keyframes --output runs/company_cpu_cloud
```

生成文件为 `dense.pcd`、`preview.ply` 和 `dense_manifest.json`。请用支持 PCD 或 PLY 的查看器检查可见范围、孔洞及几何质量。

## 8. 部署验收

下面的测试用合成数据检查几何、点云融合、配准、参考包校验及本地任务接口，可以在没有模型权重或录制数据时运行。任务接口测试会监听本地回环端口。

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 PYTHONPATH=.:offline \
  .venv/bin/python -m unittest test_registration mission.test_mission \
  offline/test_geometry.py offline/test_color_fusion.py offline/test_packaging.py
```

公司服务器首次验收时，再用一段短录制检查驱动、CUDA 建图、深度推理和地图浏览。通过后处理完整录制。

## 致谢

感谢以下项目的作者和维护者。DECXIN 专用集成由 **Zezhi668** 维护，上游代码保留原作者署名、许可证与版权声明。使用的版本和本地改动记录在 [UPSTREAM.json](UPSTREAM.json) 和 [offline/UPSTREAM.json](offline/UPSTREAM.json)。

- **ORB-SLAM3** 提供双目惯性定位与建图。感谢 Carlos Campos、Richard Elvira、Juan J. Gómez Rodríguez、José M. M. Montiel、Juan D. Tardós、Raúl Mur-Artal 和 UZ-SLAMLab 团队。 [ORB-SLAM3](https://github.com/UZ-SLAMLab/ORB_SLAM3)
- **Photo-SLAM** 提供建图框架。感谢 Huajian Huang、Longwei Li、Hui Cheng 和 Sai-Kit Yeung。 [Photo-SLAM](https://github.com/HuajianUP/Photo-SLAM)
- **FoundationStereo** 提供双目深度估计。感谢 Bowen Wen、Matthew Trepte、Joseph Aribido、Jan Kautz、Orazio Gallo 和 Stan Birchfield。 [FoundationStereo](https://github.com/NVlabs/FoundationStereo)
- **Open3D、OpenCV 和 Viser** 提供点云融合、图像处理和浏览器查看。感谢 Qian-Yi Zhou、Jaesik Park、Vladlen Koltun、Brent Yi 和各项目贡献者。 [Open3D](https://github.com/isl-org/Open3D) · [OpenCV](https://github.com/opencv/opencv) · [Viser](https://github.com/viser-project/viser)
- **3D Gaussian Splatting、DN-Splatter 和 DiskChunGS** 为保留的高斯建图实验提供方法与代码。感谢 Bernhard Kerbl、Georgios Kopanas、Thomas Leimkühler、George Drettakis、Matias Turkulainen、Casimir Feldmann 及其合作者。 [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting) · [DN-Splatter](https://github.com/maturk/dn-splatter) · [DiskChunGS](https://github.com/leggedrobotics/DiskChunGS)
- 同时感谢 DBoW2、g2o、Sophus、Kalibr、OKVIS2-X、Nerfstudio、gsplat、PyTorch 和 ROS 2 团队，以及提供 LSM6DSV 参考驱动的 STMicroelectronics。
