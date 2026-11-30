DECXIN Mapping Host
===================

Maintained by Zezhi668 (https://github.com/Zezhi668)

This is the DECXIN mapping integration for the company host. It processes
calibrated stereo camera and IMU data into a metric ORB feature atlas, sparse
geometry, and camera trajectories. The dense workflow fuses stereo depth
and camera color into an RGB point cloud in the same map frame.

Get the source
--------------

Sign in with a GitHub account that has access to the private repository.
Use Code > Download ZIP. To clone from a host with a GitHub SSH key, run
the following commands.

  git clone git@github.com:Zezhi668/decxin-mapping-host.git
  cd decxin-mapping-host

The checkout contains the mapping source, the adapted Photo-SLAM source
and its compressed ORB vocabulary, and the company ROS workspace tools.
Transfer recordings, rig calibration, and completed site maps through
the company's approved file-transfer channel. The Git checkout excludes
those assets, model weights, installed environments, build products,
runtime credentials, OS images, and the separate UAV navigation project.

1. Validate the host Python environment
---------------------------------------

On x86_64 Linux with Python 3.11 and venv available, run from the project
root. These tests use synthetic inputs and can run on a CPU-only host.

  python3.11 -m venv .venv
  .venv/bin/python -m pip install 'numpy<2' scipy \
      'opencv-python<4.12' open3d==0.18.0 plyfile viser==1.1.1
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 PYTHONPATH=.:offline \
      .venv/bin/python -m unittest test_registration mission.test_mission \
      offline/test_geometry.py offline/test_color_fusion.py offline/test_packaging.py

2. Fuse an existing stereo keyframe export on a CPU host
---------------------------------------------------------

If the company SI/ROS workstation already exported rectified keyframes,
the host can fuse them using OpenCV stereo matching and Open3D. Copy the
whole keyframe directory, including manifest.json, left/ and right/ images,
and both rectification masks. The manifest binds the camera poses to the
source atlas. The normal exporter is the decxin_dense_map.py export
subcommand in the company's SI workspace, using its bag reader, final
per-map keyframe trajectory, and matching atlas.

  .venv/bin/python company_scenes/lab2_v1/workspace/tools/decxin_dense_map.py \
      fuse /path/to/rectified-keyframes --output runs/company_cpu_cloud

The command writes dense.pcd, preview.ply, and dense_manifest.json in a
new output directory. Open the PCD or PLY in a compatible 3D viewer.
Inspect depth coverage and geometry before reusing the cloud.

3. Build a native atlas on a CUDA host
-------------------------------------

The reference build targets x86_64 Ubuntu 20.04, CUDA 11.8 and an NVIDIA
Ampere GPU with compute capability 8.6, such as the RTX 3090. Install a
compatible NVIDIA driver and CUDA toolkit, CMake 3.20 or newer, and the
system development packages below. Set DECXIN_CUDA_ROOT if the toolkit is
installed elsewhere. The build downloads OpenCV 4.8 with CUDA/contrib,
LibTorch 2.0.1+cu118, and cuDNN 8.9.7 into the checkout.

  sudo apt install build-essential curl unzip libeigen3-dev libboost-all-dev \
      libssl-dev libjsoncpp-dev libopengl-dev libglfw3-dev libglm-dev
  export DECXIN_MAPPING_ROOT="$PWD"
  export DECXIN_CUDA_ROOT="${DECXIN_CUDA_ROOT:-/usr/local/cuda-11.8}"
  nvidia-smi
  BUILD_JOBS=2 bash build_photoslam.sh

Use a complete DECXIN export containing stereo.csv, imu.csv, orbslam3.yaml,
source_calibration.yaml, export_manifest.json, and the left/ and right/
PNG sequences. The stereo CSV columns are stamp_ns,left,right,raw_stamp_ns.
The IMU CSV columns are stamp_ns,gx,gy,gz,ax,ay,az in rad/s and m/s^2.
Keep IMU coverage on both sides of the image interval. The export uses
rectified images and applies the calibrated camera time shift once.

For a raw bag, use tools/export_decxin_photoslam.py from the company
ROS 2 Humble / DECXIN SI workspace. The matching SI bag_reader.py under
orb_slam3_si/scripts and the bag's saved decxin/decxin_slam.yaml are
required. The exporter is included under company_scenes/lab2_v1/workspace/
for use with that runtime. Keep the export and native run paths stable
during reconstruction because the manifests record the resolved paths.

  mkdir -p runs
  bash run_photoslam.sh /path/to/export runs/company_native --frontend-only
  python3 review_run.py runs/company_native

For a first pass, make a short export on the bag workstation with
--seconds 30 and run it with a separate output name. The runner requires
CUDA in front-end-only mode. The native run
contains Map.osa, NativeMaps.json, per-map PCD and camera trajectories,
TrackingHealth.csv, and Review.json after the review command. The dense
reference step requires one retained map with initialized IMU and matching
calibration and exposure timestamps. Review tracking gaps and map splits
before continuing.

4. Reconstruct a colored reference with licensed stereo depth
-------------------------------------------------------------

The pinned FoundationStereo source and checkpoint are the research
configuration. See the upstream terms below before running this workflow
for company use. The CUDA build above also includes Photo-SLAM's
research-licensed Gaussian code. The CPU workflow in section 2 operates
with company-supplied keyframes and uses OpenCV and Open3D.

For an authorized research run, install Conda and point CONDA_EXE to its
executable. The installer creates isolated environments and fetches the
pinned depth model and optional historical Gaussian training dependencies.
Use fresh output paths for each stage.

  bash offline/install.sh
  vocab="$PWD/Photo-SLAM/ORB-SLAM3/Vocabulary/ORBvoc.txt"
  export LD_LIBRARY_PATH="$PWD/deps/libtorch/lib:$PWD/deps/cudnn/lib:$PWD/deps/opencv/lib:$DECXIN_CUDA_ROOT/lib64:${LD_LIBRARY_PATH:-}"
  Photo-SLAM/bin/decxin_refine_atlas "$vocab" /path/to/export \
      runs/company_native runs/company_refined
  python3 review_run.py runs/company_refined
  bash offline/run_reference_color.sh /path/to/export runs/company_refined \
      runs/company_color_work references/company_color

The final folder holds dense/point_cloud.ply and lighter browser assets,
the descriptor-bearing atlas, calibration, poses, reports, and a reference
manifest with checksums. Keep these together. Coordinates are in a local
metric map frame. Defining an origin and heading for a local ENU display
requires physical reference points.

For browser inspection on the host, run these in separate terminals from
the checkout. The first command creates a local token inside the bundle.

  .venv/bin/python -m mission.onboard references/company_color --no-ros
  .venv/bin/python offline/view_mission.py references/company_color \
      --mission-url http://127.0.0.1:8091 \
      --token-file references/company_color/mission/api_token --port 8090

Open http://127.0.0.1:8090 on the host. For a remote workstation, forward
port 8090 over SSH and open the same address in its browser. Live reference
localization requires the compatible DECXIN SI ROS runtime and the exact
atlas and vocabulary. install_reference.py verifies and copies the sparse
artifacts for that runtime.

Special thanks
--------------

Thank you to the researchers and maintainers whose projects made this
integration possible.

  - Photo-SLAM. Huajian Huang, Longwei Li, Hui Cheng, and Sai-Kit Yeung.
    https://github.com/HuajianUP/Photo-SLAM
  - ORB-SLAM3. Carlos Campos, Richard Elvira, Juan J. Gómez Rodríguez,
    José M. M. Montiel, Juan D. Tardós, and the UZ-SLAMLab team. Thanks
    also to Raúl Mur-Artal and the original ORB-SLAM contributors.
    https://github.com/UZ-SLAMLab/ORB_SLAM3
  - 3D Gaussian Splatting. Bernhard Kerbl, Georgios Kopanas,
    Thomas Leimkühler, and George Drettakis, and the Inria/MPII teams.
    https://github.com/graphdeco-inria/gaussian-splatting
  - FoundationStereo. Bowen Wen, Matthew Trepte, Joseph Aribido, Jan Kautz,
    Orazio Gallo, and Stan Birchfield at NVIDIA.
    https://github.com/NVlabs/FoundationStereo
  - Open3D. Qian-Yi Zhou, Jaesik Park, Vladlen Koltun, and contributors.
    https://github.com/isl-org/Open3D
  - OpenCV. The OpenCV and opencv_contrib maintainers and contributors.
    https://github.com/opencv/opencv
  - Viser. Brent Yi and the Viser contributors.
    https://github.com/viser-project/viser
  - DN-Splatter. Matias Turkulainen, Xuqian Ren, Iaroslav Melekhov,
    Otto Seiskari, Esa Rahtu, and Juho Kannala.
    https://github.com/maturk/dn-splatter
  - DiskChunGS. Casimir Feldmann, Max Wilder-Smith, Vaishakh Patil,
    Michael Niemeyer, Michael Oechsle, Keisuke Tateno, and Marco Hutter.
    https://github.com/leggedrobotics/DiskChunGS
  - Thanks also to Dorian Gálvez-López and Juan D. Tardós for DBoW2,
    the g2o and Sophus teams for optimization and geometry, and the
    Dear ImGui and tinyply contributors for viewer and file support.
  - The Kalibr, OKVIS2-X, Nerfstudio, gsplat, PyTorch and ROS 2
    contributors provided calibration, mapping and runtime tools.
    Thanks to STMicroelectronics for the LSM6DSV driver reference.

Zezhi668 maintains the DECXIN-specific integration. The upstream authors
retain authorship and rights to their components. Original notices are
included with the vendored source. See Photo-SLAM/LICENSE,
Photo-SLAM/LICENSE.md, UPSTREAM.json, and offline/UPSTREAM.json for terms
and pinned revisions. Read the upstream licenses for the libraries and
model weights used by your chosen workflow. The included Photo-SLAM
Gaussian implementation and the pinned FoundationStereo research release
have noncommercial use terms. NVIDIA lists its separately offered model
and applicable terms on its model catalog.
  https://catalog.ngc.nvidia.com/orgs/nvidia/tao/models/foundationstereo
