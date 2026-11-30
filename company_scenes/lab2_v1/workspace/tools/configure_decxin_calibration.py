#!/usr/bin/env python3
"""Restore ST-unit-corrected DECXIN settings, or regenerate legacy reports."""
import argparse
import json
import re
from pathlib import Path

import numpy as np

WORKSPACE = Path(__file__).resolve().parents[1]
CONFIG = WORKSPACE / "src/orbslam3_decxin/config"
NUMBER = r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?"


def matrix(text, label, rows, cols):
    match = re.search(label, text)
    if not match:
        raise ValueError(f"Missing calibration field: {label}")
    values = re.findall(NUMBER, text[match.end():])[:rows * cols]
    if len(values) != rows * cols:
        raise ValueError(f"Incomplete matrix: {label}")
    return np.array(values, dtype=float).reshape(rows, cols)


def rotation(value):
    # Printed reports round matrices. Recover an orthonormal rotation before
    # constructing Sophus SE3 (which rejects non-orthogonal matrices).
    u, _, vt = np.linalg.svd(value)
    result = u @ vt
    if np.linalg.det(result) < 0:
        u[:, -1] *= -1
        result = u @ vt
    return result


def opencv(name, value, dtype="d"):
    values = ", ".join(f"{v:.12g}" for v in value.flat)
    return (f"{name}: !!opencv-matrix\n   rows: {value.shape[0]}\n"
            f"   cols: {value.shape[1]}\n   dt: {dtype}\n   data: [{values}]\n")


def generate(stereo_path, imucam_path, imu_frequency=None):
    stereo = stereo_path.read_text()
    imucam = imucam_path.read_text()
    left, right = stereo.split("[右目 narrow_stereo/right]", 1)
    kl = matrix(left, r"K \(camera matrix\):", 3, 3)
    kr = matrix(right, r"K:", 3, 3)
    dl = matrix(left, r"D \(distortion k1 k2 p1 p2 k3\):", 1, 5)
    dr = matrix(right, r"D:", 1, 5)
    rl = rotation(matrix(left, r"R \(rectification\):", 3, 3))
    rr = rotation(matrix(right, r"R:\s*", 3, 3))
    pl = matrix(left, r"P \(projection\):", 3, 4)
    pr = matrix(right, r"P:\s*", 3, 4)
    t_ic = matrix(imucam, r"T_ic:\s*\(cam0 to imu0\):", 4, 4)
    t_ic[:3, :3] = rotation(t_ic[:3, :3])
    rect_to_raw = np.eye(4)
    rect_to_raw[:3, :3] = rl.T
    # ORB Tbc maps camera coordinates into the IMU body. Rectified camera
    # coordinates must first be rotated back to the original camera frame.
    t_bc = t_ic @ rect_to_raw
    shift = float(re.search(r"t_imu = t_cam \+ shift\)\s*(" + NUMBER + ")", imucam)[1])
    rate = float(re.search(r"Update rate:\s*(" + NUMBER + ")", imucam)[1])
    if imu_frequency is not None:
        if not np.isfinite(imu_frequency) or imu_frequency <= 0:
            raise ValueError("IMU frequency must be positive")
        rate = imu_frequency
    out = "%YAML:1.0\n---\n"
    out += ("# DECXIN 640x512 cropped/resized raw input; wrapper rectifies it.\n"
            "# Sources: calibration_sources/stereo.txt and imucam.txt.\n"
            "# Camera.* describes RECTIFIED output; LEFT/RIGHT.* describes RAW input.\n"
            "# Tbc = Kalibr T_ic * [LEFT.R^T, 0], camera -> IMU body.\n"
            "# Camera.timeshift is added to image stamps: t_imu = t_cam + shift.\n"
            "# IMU rate uses unique hardware samples; old bag message counts included overlap.\n"
            "Camera.type: \"PinHole\"\n")
    for key, val in (("fx", pl[0, 0]), ("fy", pl[1, 1]), ("cx", pl[0, 2]), ("cy", pl[1, 2])):
        out += f"Camera.{key}: {val:.12f}\n"
    out += ("Camera.k1: 0.0\nCamera.k2: 0.0\nCamera.p1: 0.0\nCamera.p2: 0.0\n"
            "Camera.width: 640\nCamera.height: 512\nCamera.fps: 15.0\nCamera.RGB: 0\n")
    out += f"Camera.bf: {-pr[0, 3]:.12f}\nCamera.timeshift: {shift:.15f}\n"
    out += "ThDepth: 40.0\nStereo.ThDepth: 40.0\n"
    out += opencv("Tbc", t_bc, "f")
    out += (f"IMU.Frequency: {int(rate + 0.5)}\n"
            "IMU.NoiseGyro: 0.0004\nIMU.NoiseAcc: 0.006\n"
            "IMU.GyroWalk: 0.000004\nIMU.AccWalk: 0.0002\n"
            "ORBextractor.nFeatures: 1200\nORBextractor.scaleFactor: 1.2\n"
            "ORBextractor.nLevels: 8\nORBextractor.iniThFAST: 20\nORBextractor.minThFAST: 7\n")
    for prefix, k, d, r, p in (("LEFT", kl, dl, rl, pl), ("RIGHT", kr, dr, rr, pr)):
        out += f"{prefix}.width: 640\n{prefix}.height: 512\n"
        for key, val in (("K", k), ("D", d), ("R", r), ("P", p)):
            out += opencv(prefix + "." + key, val)
    out += ("Viewer.KeyFrameSize: 0.05\nViewer.KeyFrameLineWidth: 1.0\n"
            "Viewer.GraphLineWidth: 0.9\nViewer.PointSize: 2.0\nViewer.CameraSize: 0.08\n"
            "Viewer.CameraLineWidth: 3.0\nViewer.ViewpointX: 0.0\nViewer.ViewpointY: -0.7\n"
            "Viewer.ViewpointZ: -1.8\nViewer.ViewpointF: 500.0\nViewer.imageViewScale: 1.0\n")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy-reports", action="store_true",
                        help="Use the historical reports instead of the current ST-unit-corrected calibration")
    parser.add_argument("--stereo", type=Path, help="Explicit legacy stereo report (selects report regeneration)")
    parser.add_argument("--imucam", type=Path, help="Explicit legacy camera/IMU report (selects report regeneration)")
    parser.add_argument("--output", type=Path, default=CONFIG / "decxin_slam.yaml")
    parser.add_argument("--imu-frequency", type=float,
                        help="Report regeneration only: unique hardware sample rate (default 304Hz)")
    args = parser.parse_args()
    if args.legacy_reports or args.stereo or args.imucam:
        stereo = args.stereo or CONFIG / "calibration_sources/stereo.txt"
        imucam = args.imucam or CONFIG / "calibration_sources/imucam.txt"
        settings = generate(stereo, imucam, args.imu_frequency if args.imu_frequency is not None else 304.0)
    else:
        if args.imu_frequency is not None:
            parser.error("--imu-frequency requires --legacy-reports or an explicit report")
        source = CONFIG / "calibration_sources/st_corrected_20261102.yaml"
        report = source.with_suffix(".json")
        status = json.loads(report.read_text())["status"]
        print(f"Using ST-unit-corrected calibration from 2026-11-02 (status: {status})")
        settings = source.read_text()
    args.output.write_text(settings)
    print(f"Wrote rectified stereo-inertial settings: {args.output}")
