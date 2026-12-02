# DECXIN offline Gaussian mapper

Build a photorealistic map from a DECXIN stereo-inertial recording. **OpenCV StereoSGBM computes depth on the CPU. DN-Splatter uses that depth and the recorded RGB images to train a 3D Gaussian map on an NVIDIA GPU.** The Orange Pi 5 Plus records the site and serves the finished map for the company demo. The GPU host is needed when building or updating a map.

![Saved DN-Splatter render of the Lab2 corridor, sampled from the completed 632,836-Gaussian map](docs/images/lab2-dn-splatter-render.png)

*Lab2, right camera at keyframe 195, held out of training. This is the 640 × 512 Gaussian render saved during the original model review. The published PNG preserves the RGB pixels of the middle panel of `model/previews/offline_039.png`. The review stores the camera photograph in its left panel. The archived preview, exported Gaussian model and published pixels are identified by SHA-256 in the [measurement record](docs/benchmark/lab2/measurements.json).*

## Lab2 benchmark

The measured host used an **Intel Core i5-14600KF, 32 GB system RAM and an RTX 3090 with 24 GB VRAM**, running Ubuntu 20.04.6 and CUDA 11.8. One run processed 456 rectified stereo pairs at 640 × 512 and trained for 30,000 steps with fixed stereo-inertial camera poses. From posed images to the packaged Gaussian reference, it took **14 min 18 s**. Training accounted for **13 min 04 s**.

| Stage | Wall time | Average CPU cores | GPU busy | Peak job RAM | Peak job VRAM |
| --- | ---: | ---: | ---: | ---: | ---: |
| Select keyframes | 0.15 s | 0.93 | 9.0% | 6.3 MiB | 0 |
| StereoSGBM, both directions | 16.84 s | 2.22 | 16.5% | 97.5 MiB | 0 |
| Filter depth, compute normals and seed Gaussians | 48.24 s | 1.07 | 20.1% | 143.6 MiB | 0 |
| Train DN-Splatter | 783.92 s | 3.25 | 87.3% | 4.67 GiB | 1.89 GiB |
| Export and review the Gaussian model | 8.49 s | 1.00 | 5.1% | 1.32 GiB | 0.80 GiB |
| Package the core reference | 0.35 s | 1.00 | 18.0% | 3.4 MiB | 0 |
| **Total to packaged map** | **857.99 s** | **3.08** | **81.3%** | **4.67 GiB** | **1.89 GiB** |

CPU usage is expressed in logical cores. Job RAM is peak process-tree PSS. GPU busy is sampled across the whole card, including other processes. Job VRAM is measured for the mapper processes. The clock starts after stereo-inertial replay and covers core packaging. Recording, transport, demo route registration and device deployment are outside that timing. Independent image scoring added **7.79 s**.

| Held-out views | Mean PSNR ↑ | Mean SSIM ↑ | Mean LPIPS-Alex ↓ | Exported map |
| ---: | ---: | ---: | ---: | ---: |
| 92 | **26.20 dB** | **0.8441** | **0.2390** | **632,836 Gaussians**, 149.7 MiB PLY |

Both cameras at every tenth stereo pose, starting with the fifth, were held out together. The other 410 pairs supplied training inputs. Scores compare native-resolution renders against the 92 held-out photographs and describe appearance along the recorded route. Loop closure and metric accuracy need separate pose or survey evidence. [Per-view scores](docs/benchmark/lab2/heldout.csv) · [Machine, stage measurements and model identity](docs/benchmark/lab2/measurements.json)

## Recommended mapper host

For one mapping job at a time, our budget configuration to evaluate is an **x86-64 Linux workstation with a desktop RTX 3060 12 GB, at least six modern CPU cores, 32 GB RAM and a 1 TB NVMe SSD**. The GPU gets priority because training occupied 91% of the measured run. Lab2 generated about 5.6 GiB of intermediate data before allowing for the recording, checkpoints and delivery copies. The 12 GB card leaves room for larger maps. Its completion time still needs measurement on the company's largest recording. The 3090 timings above are the measured baseline. [NVIDIA RTX 3060 memory specifications](https://www.nvidia.com/en-us/geforce/graphics-cards/30-series/rtx-3060-3060ti/)

The **8 GB OPi5 Plus** can remain the only box deployed at the site. It supplies the camera poses and serves the completed scene to a browser. Its RK3588 has a Mali GPU. The DN-Splatter training stage uses CUDA gsplat on the mapping workstation. A shared workstation can be disconnected after the scene package is returned. [Orange Pi 5 Plus hardware manual](https://orangepi.net/wp-content/uploads/2023/07/OrangePi_5_Plus_RK3588_user-manual_v1.5.1.pdf) · [gsplat](https://github.com/nerfstudio-project/gsplat)

## What moves between machines

| Step | Required input | Output |
| --- | --- | --- |
| 1. Record on the OPi | DECXIN stereo cameras, IMU and the calibration for that physical rig | Finalized ROS 2 bag with `metadata.yaml`, all `*.db3` parts and `decxin/decxin_slam.yaml` |
| 2. Replay and export in the company SI workspace | The complete bag, installed ROS 2 Humble/SI runtime and its `ORBvoc.txt` | `reference/dataset/` with rectified images, `stereo.csv`, `orbslam3.yaml` and `export_manifest.json`. `reference/native/` contains `Map.osa`, final keyframe poses and their provenance |
| 3. Compute stereo priors on the mapper CPU | Both reference directories from the same export | `dataset/selection.json`, left and right metric depth in `raw_depth/`, filtered `depths/`, `normals/`, `seed_points.ply` and `transforms.json` |
| 4. Train and review on the mapper GPU | Prepared RGB, poses, depth, normals and seeds | `model/point_cloud.ply` with trained Gaussian position, scale, orientation, opacity and colour coefficients, plus `model/Review.json` |
| 5. Package and return | Reviewed model, original `reference/`, matching vocabulary, scene name and route start/end times | Complete scene directory with `gaussian/point_cloud.ply`, `atlas/Map.osa`, `poses/`, `trajectories/demo/`, `reference_bundle.json`, `ReturnReady.json` and `SHA256SUMS` |

Transfer `reference/` and the matching vocabulary **to the mapper**. Transfer the **whole finished scene** back to the OPi. Preserve the input directory paths on the mapper until review and packaging finish, since prepared images refer back to the exported files.

## Install the mapper once

On the NVIDIA workstation, install a compatible NVIDIA driver, the **CUDA 11.8 toolkit** including `nvcc`, and Conda. The commands below use Bash and an x86-64 Ubuntu host. Compute capability `8.6` applies to the measured RTX 3090 and the recommended RTX 3060. [CUDA 11.8 installation guide](https://docs.nvidia.com/cuda/archive/11.8.0/cuda-installation-guide-linux/index.html) · [Conda on Linux](https://docs.conda.io/projects/conda/en/stable/user-guide/install/linux.html)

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

Run the installer online as the user who will build maps. It pins OpenCV 4.11 in the stereo environment and installs PyTorch 2.1.2+cu118, Nerfstudio 1.1.3, gsplat 1.0.0 and the pinned DN-Splatter source in the training environment. StereoSGBM uses fixed matching parameters and requires no learned stereo weights. The installer caches the AlexNet backbone used by the LPIPS image metric. Keep that user's Torch cache available for offline runs. The mapper uses a 5-pixel block and 96 disparities at Lab2 resolution, checks left/right agreement and keeps metric depths between 0.25 and 10 m. [Torchvision AlexNet weights](https://docs.pytorch.org/vision/0.16/models/generated/torchvision.models.alexnet.html)

## Build and deploy one scene

**On the OPi**, use the installed company SI workspace, including its recorder, ROS 2 Humble runtime and calibration profiles. The example uses a new scene called `lab2_new`. Set the rig profile to the physical camera's calibration. Stop recording with Ctrl+C and wait for finalization before replay.

```bash
cd /path/to/company-si-workspace
source /opt/ros/humble/setup.bash
bash tools/record_company_scene.sh --scene lab2_new --calibration-profile decxin_01 \
  --output /data/bags/lab2_new
python3 tools/prepare_company_reconstruction.py /data/bags/lab2_new \
  --scene lab2_new --output /data/prepared/lab2_new
```

Copy `/data/prepared/lab2_new/reference/` to `datasets/lab2_new/reference/` in the mapper checkout. Copy the SI runtime's `$HOME/ORB_SLAM3/Vocabulary/ORBvoc.txt` to `datasets/lab2_new/ORBvoc.txt`. Teams that already have these matching files can begin here.

**On the mapping workstation**, run from the repository root. The first command runs depth, preparation, 30,000 training steps and model review. Use new experiment and delivery directories. The route times shown are for Lab2. For another recording, enter its route interval in seconds relative to the first exposure covered by the IMU.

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

**Back on the OPi**, copy `references/lab2_new/` into the installed company SI workspace as `maps/lab2_new/`. This workspace supplies the deployed WebGL viewer assets and scene catalog. With the viewer and scene services stopped, run the following from that workspace.

```bash
(cd maps/lab2_new && sha256sum -c SHA256SUMS)
python3 tools/demo_scene.py register lab2_new --bundle maps/lab2_new --live-only
bash tools/start_company_viewer.sh --scene lab2_new
```

Open `http://<OPi-address>:8080/?scene=lab2_new` in the company browser. Registration is needed once per new scene. The browser draws the Gaussians from the packaged model.

## Credits

Zezhi668 maintains the DECXIN integration, stereo-inertial handoff and deployment workflow. Special thanks to the OpenCV contributors and Heiko Hirschmüller for semi-global stereo matching, Carlos Campos and the ORB-SLAM3 authors for stereo-inertial SLAM, Matias Turkulainen and the DN-Splatter authors for depth- and normal-supervised Gaussian mapping, and the Nerfstudio, gsplat and PyTorch teams for training and rasterization. We also acknowledge Bernhard Kerbl and the original 3D Gaussian Splatting authors. Upstream notices and licenses accompany their respective components. [OpenCV StereoSGBM](https://docs.opencv.org/4.x/d2/d85/classcv_1_1StereoSGBM.html) · [ORB-SLAM3](https://github.com/UZ-SLAMLab/ORB_SLAM3) · [DN-Splatter](https://github.com/maturk/dn-splatter) · [Project upstream records](UPSTREAM.json) · [Mapper upstream records](offline/UPSTREAM.json)
