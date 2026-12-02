# DECXIN 离线三维高斯建图

本项目将 DECXIN 双目惯性录制数据重建为可在浏览器中查看的三维高斯地图（3DGS）。**OpenCV StereoSGBM 在 CPU 上估计双目深度，DN-Splatter 在 NVIDIA GPU 上结合深度和录制的 RGB 图像训练高斯地图。** Orange Pi 5 Plus（下文简称 OPi）负责现场录制和地图展示。制作或更新地图时使用 GPU 建图主机。

![从已建成的 Lab2 地图中提取的走廊渲染图，模型包含 632,836 个三维高斯](docs/images/lab2-dn-splatter-render.png)

*上图取自 Lab2 地图建成时保存的渲染结果。视角对应第 195 个关键帧的右目相机，该帧的双目图像留作评估。归档预览 `model/previews/offline_039.png` 的左栏是相机实拍图，中栏是模型渲染图。首页展示的是中栏原始的 640 × 512 RGB 图像。* [归档预览、模型与首页图像的 SHA-256 校验值](docs/benchmark/lab2/measurements.json)

<a name="remote-monitor"></a>

## 远程监视器演示

![Lab2 远程监视器截图。左侧是工作台和货架的三维高斯渲染画面，绿色线条是相机轨迹，右侧是监视器控制面板。](docs/images/web-viewer.png)

工作站上的监视服务载入了同一张 Lab2 地图，右侧面板显示 `632,836 Gaussians`。在 `Recorded camera` 中选择编号 `24`，即可从第 25 个关键帧的位置查看实验室。绿色细线连接双目惯性系统记录的相机位置。

截图直接取自工作站上的浏览器客户端。本次使用已保存的位姿，右栏的 `Localization unavailable` 表示截图时没有实时定位输入。 [打开 1600 × 1000 原图](docs/images/web-viewer.png?raw=1) · [主机监视器程序](offline/view_mission.py)

<a name="lab2-benchmark"></a>

## Lab2 性能与画质实测

测试主机配备 **Intel Core i5-14600KF、32 GB 内存和 RTX 3090（24 GB 显存）**，运行 Ubuntu 20.04.6 和 CUDA 11.8。单次任务处理了 456 对经过校正的 640 × 512 双目关键帧。训练期间固定双目惯性建图得到的相机位姿，共训练 30,000 步。从读取带位姿的图像到完成高斯参考地图打包，共用 **14 分 18 秒**，其中高斯训练用时 **13 分 04 秒**。

| 阶段 | 耗时 | 平均占用 CPU 逻辑核数 | 整卡 GPU 利用率 | 作业峰值内存 | 作业峰值显存 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 选择关键帧 | 0.15 秒 | 0.93 | 9.0% | 6.3 MiB | 0 |
| StereoSGBM 双向匹配 | 16.84 秒 | 2.22 | 16.5% | 97.5 MiB | 0 |
| 过滤深度、计算法线并生成初始高斯点 | 48.24 秒 | 1.07 | 20.1% | 143.6 MiB | 0 |
| 训练 DN-Splatter | 783.92 秒 | 3.25 | 87.3% | 4.67 GiB | 1.89 GiB |
| 导出并复核高斯模型 | 8.49 秒 | 1.00 | 5.1% | 1.32 GiB | 0.80 GiB |
| 打包核心参考地图 | 0.35 秒 | 1.00 | 18.0% | 3.4 MiB | 0 |
| **合计（至打包完成）** | **857.99 秒** | **3.08** | **81.3%** | **4.67 GiB** | **1.89 GiB** |

CPU 占用按逻辑核数折算。作业内存按建图进程树的 PSS 峰值统计，共享内存按比例分摊。GPU 利用率采样自整张显卡，包含其他进程的活动。作业显存只统计建图进程。计时从双目惯性回放完成后开始，到核心参考地图打包完成为止。录制、文件传输、演示路线注册和设备部署另计。单独计算下表的画质指标用时 **7.79 秒**。

| 留出评估的视图数 | 平均 PSNR ↑ | 平均 SSIM ↑ | 平均 LPIPS-Alex ↓ | 导出模型 |
| ---: | ---: | ---: | ---: | ---: |
| 92 | **26.20 dB** | **0.8441** | **0.2390** | **632,836 个高斯**，PLY 文件 149.7 MiB |

从第 5 对关键帧起，每隔 10 对将左右两张图像一同留作评估，其余 410 对用于训练。画质指标逐视角比较原始分辨率下的模型渲染图和 92 张留出的实拍照片，反映沿录制路线的画面还原效果。评估回环效果和地图的几何精度，还需要独立的位姿参考或实地测量数据。 [逐视图评分](docs/benchmark/lab2/heldout.csv) · [主机配置、各阶段实测数据与模型校验值](docs/benchmark/lab2/measurements.json)

<a name="recommended-mapper-host"></a>

## 建图主机配置建议

如果每次只运行一个建图任务，建议公司先评估一台 **x86-64 Linux 工作站**，配备桌面版 **RTX 3060（12 GB 显存）**、至少 6 核的现代处理器、**32 GB 内存和 1 TB NVMe 固态硬盘**。Lab2 实测中，训练占总耗时的 91%，配置预算应优先考虑 GPU。单次 Lab2 任务生成约 5.6 GiB 中间数据，还需为原始录制、训练检查点和交付副本预留磁盘空间。12 GB 显存为更大的地图留出余量。上表时间实测于 RTX 3090，采购前宜用公司规模最大的录制数据在 RTX 3060 上确认完成时间。 [NVIDIA RTX 3060 显存规格](https://www.nvidia.com/en-us/geforce/graphics-cards/30-series/rtx-3060-3060ti/)

现场可以只部署一台 **Orange Pi 5 Plus（8 GB）**。它负责提供相机位姿，并将建好的场景通过网页展示给现场用户。OPi 的 RK3588 配备 Mali GPU。DN-Splatter 在建图工作站上借助 CUDA 和 gsplat 完成训练。场景包传回 OPi 后即可断开共享工作站。 [Orange Pi 5 Plus 硬件手册](https://orangepi.net/wp-content/uploads/2023/07/OrangePi_5_Plus_RK3588_user-manual_v1.5.1.pdf) · [gsplat 项目](https://github.com/nerfstudio-project/gsplat)

<a name="what-moves-between-machines"></a>

## 各步输入、输出与设备间传输

| 步骤 | 所需输入 | 输出 |
| --- | --- | --- |
| 1. 在 OPi 上录制 | DECXIN 双目相机、IMU 和对应设备的标定配置 | 已完整写盘的 ROS 2 bag，含 `metadata.yaml`、全部 `*.db3` 分片和 `decxin/decxin_slam.yaml` |
| 2. 在公司双目惯性（SI）工作区回放并导出 | 完整 bag、已安装的 ROS 2 Humble 和 SI 运行环境，以及该环境使用的 `ORBvoc.txt` | `reference/dataset/` 含校正后的左右图像、`stereo.csv`、`orbslam3.yaml` 和 `export_manifest.json`。`reference/native/` 含 `Map.osa`、最终关键帧位姿及其来源记录 |
| 3. 在建图主机 CPU 上生成双目深度先验 | 同一次导出的上述两个参考目录 | 实验目录中的 `dataset/selection.json`。同一 `dataset/` 下还包含左右目的米制深度 `raw_depth/`、过滤后的深度 `depths/`、法线 `normals/`、初始高斯点 `seed_points.ply` 和相机参数与位姿 `transforms.json` |
| 4. 在建图主机 GPU 上训练并复核 | 准备好的 RGB 图像、位姿、深度、法线和初始高斯点 | `model/point_cloud.ply` 保存训练后的高斯位置、尺度、旋转、不透明度和颜色系数。`model/Review.json` 保存复核结果 |
| 5. 打包并传回 OPi | 已复核的模型、原始 `reference/`、配套词汇表、场景名和路线起止时间 | 完整场景目录，含 `gaussian/point_cloud.ply`、`atlas/Map.osa`、`poses/`、`trajectories/demo/`、`reference_bundle.json`、`ReturnReady.json` 和 `SHA256SUMS` |

**从 OPi 向建图主机**传输 `reference/` 和配套词汇表。**从建图主机向 OPi** 传回整个成品场景目录。准备好的训练图像引用了导出的原始文件，因此在复核和打包完成前，请保持建图主机上的输入目录路径稳定。

<a name="install-the-mapper-once"></a>

## 首次安装建图环境

在 NVIDIA 工作站上安装兼容的 NVIDIA 驱动、包含 `nvcc` 的 **CUDA 11.8 工具包**和 Conda。以下命令适用于 x86-64 Ubuntu 主机，在 Bash 中执行。计算能力 `8.6` 适用于实测的 RTX 3090 和建议评估的 RTX 3060。 [CUDA 11.8 安装指南](https://docs.nvidia.com/cuda/archive/11.8.0/cuda-installation-guide-linux/index.html) · [Linux 上安装 Conda](https://docs.conda.io/projects/conda/en/stable/user-guide/install/linux.html)

```bash
sudo apt update
sudo apt install -y build-essential ca-certificates curl git libgl1 libglib2.0-0
git clone https://github.com/Zezhi668/decxin-mapping-host.git
cd decxin-mapping-host
export CUDA_HOME=/usr/local/cuda-11.8
export PATH="$CUDA_HOME/bin:$PATH"
export TORCH_CUDA_ARCH_LIST=8.6
export CONDA_EXE="${CONDA_EXE:-$HOME/miniconda3/bin/conda}"
nvidia-smi
nvcc --version
bash offline/install.sh
```

首次安装时，用今后执行建图的同一用户账号联网运行安装脚本。脚本在双目深度环境中安装 OpenCV 4.11，在训练环境中安装 PyTorch 2.1.2+cu118、Nerfstudio 1.1.3、gsplat 1.0.0 和固定版本的 DN-Splatter 源码。StereoSGBM 采用固定匹配参数，无需下载双目深度模型权重。安装脚本会缓存 LPIPS 画质指标所用的 AlexNet 权重，离线运行时需保留该用户的 Torch 缓存。在 Lab2 的分辨率下，匹配窗口为 5 × 5 像素，搜索 96 个视差值，经左右一致性检查后保留 0.25 至 10 米范围内的有效深度。 [Torchvision 的 AlexNet 权重](https://docs.pytorch.org/vision/0.16/models/generated/torchvision.models.alexnet.html)

<a name="build-and-deploy-one-scene"></a>

## 构建与部署一个场景

**在 OPi 上录制并导出。** 使用已安装录制工具、ROS 2 Humble 运行环境及标定配置的公司 SI 工作区。下例创建新场景 `lab2_new`。请将示例中的 `decxin_01` 替换为这台相机实际使用的标定配置。按 Ctrl+C 结束录制，等待 bag 完整写盘后再执行回放导出命令。

```bash
cd /path/to/company-si-workspace
source /opt/ros/humble/setup.bash
bash tools/record_company_scene.sh --scene lab2_new --calibration-profile decxin_01 \
  --output /data/bags/lab2_new
python3 tools/prepare_company_reconstruction.py /data/bags/lab2_new \
  --scene lab2_new --output /data/prepared/lab2_new
```

将 `/data/prepared/lab2_new/reference/` 整个目录复制到建图主机仓库的 `datasets/lab2_new/reference/`，再将 SI 运行环境使用的 `$HOME/ORB_SLAM3/Vocabulary/ORBvoc.txt` 复制到 `datasets/lab2_new/ORBvoc.txt`。已收到这两项配套数据的团队可直接开始建图。

**在建图工作站上训练并打包。** 在仓库根目录执行下列命令，为当次实验和交付包分别使用新目录。`run_pipeline.sh` 依次完成深度估计、训练数据准备、30,000 步训练和模型复核。打包命令中的 `--start 45 --end 165.8` 是 Lab2 的演示路线区间。处理其他录制时，以首个有 IMU 数据覆盖的相机曝光时刻为零点，按秒填写实际路线起止时间。

```bash
scene=lab2_new
reference="$PWD/datasets/$scene/reference"
experiment="$PWD/runs/$scene"
scene_tools="$PWD/company_scenes/lab2_v1/workspace/tools"

bash offline/run_pipeline.sh "$reference/dataset" "$reference/native" "$experiment"
offline/train-env/bin/python "$scene_tools/finish_company_reconstruction.py" \
  --reference "$reference" --dense-run "$experiment/model" \
  --vocabulary "$PWD/datasets/$scene/ORBvoc.txt" --scene "$scene" \
  --start 45 --end 165.8 --output "$PWD/references/$scene"
```

**将场景部署回 OPi。** 将建图工作站上的整个 `references/lab2_new/` 目录复制到 OPi 已安装的公司 SI 工作区，目标路径为 `maps/lab2_new/`。该工作区提供 WebGL 查看器资源和场景目录配置。在查看器和场景服务均已停止时，从工作区根目录执行下列命令。

```bash
(cd maps/lab2_new && sha256sum -c SHA256SUMS)
python3 tools/demo_scene.py register lab2_new --bundle maps/lab2_new --live-only
bash tools/start_company_viewer.sh --scene lab2_new
```

在公司浏览器中打开 `http://<OPi-address>:8080/?scene=lab2_new`，将 `<OPi-address>` 替换为 OPi 的实际地址。每个新场景注册一次即可，浏览器会使用场景包中的模型渲染高斯地图。

<a name="credits"></a>

## 致谢

Zezhi668 负责 DECXIN 系统集成、双目惯性建图数据交接和部署流程的维护。感谢 Heiko Hirschmüller 提出半全局匹配方法，感谢 OpenCV 贡献者提供 StereoSGBM 实现。感谢 Carlos Campos 和 ORB-SLAM3 团队在双目惯性定位与建图方面的工作，感谢 Matias Turkulainen 和 DN-Splatter 团队提出以深度和法线监督高斯训练的方法。感谢 Bernhard Kerbl 及其合作者提出三维高斯泼溅（3D Gaussian Splatting），也感谢 Nerfstudio、gsplat 和 PyTorch 团队提供训练与光栅化工具。各上游项目的版权声明与许可证随相应组件保留。 [OpenCV StereoSGBM](https://docs.opencv.org/4.x/d2/d85/classcv_1_1StereoSGBM.html) · [ORB-SLAM3](https://github.com/UZ-SLAMLab/ORB_SLAM3) · [DN-Splatter](https://github.com/maturk/dn-splatter) · [项目上游记录](UPSTREAM.json) · [建图组件上游记录](offline/UPSTREAM.json)
