#!/usr/bin/env python3
"""Measure an already running DECXIN driver's timing and stereo geometry.

Source the ROS 2 environment before running this script. It subscribes only;
it does not start a camera, SLAM process, or viewer. Descriptor matching and
fundamental-matrix RANSAC do not assume that the supplied rectification is
correct. Vertical residuals are measured afterwards on those correspondences.
"""
import argparse
from collections import OrderedDict
import json
import math
from pathlib import Path
import time

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image, Imu


WORKSPACE = Path(__file__).resolve().parents[1]


def stamp_ns(message):
    return message.header.stamp.sec * 1_000_000_000 + message.header.stamp.nanosec


def summarize(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not values.size:
        return None
    return {"count": int(values.size), "median": float(np.median(values)),
            "p90": float(np.percentile(values, 90)), "min": float(values.min()),
            "max": float(values.max())}


def cadence(stamps):
    if not stamps:
        return {"received": 0, "unique": 0}
    ordered = np.asarray(stamps, dtype=np.int64)
    unique = np.unique(ordered)
    steps = np.diff(unique) / 1e9
    median = float(np.median(steps)) if steps.size else None
    gaps = steps[steps > median * 1.5] if median else np.array([])
    return {"received": len(stamps), "unique": int(unique.size),
            "duplicate_stamps": int(len(stamps) - unique.size),
            "backwards_arrivals": int(np.count_nonzero(np.diff(ordered) < 0)),
            "first_stamp_ns": int(unique[0]), "last_stamp_ns": int(unique[-1]),
            "span_s": float((unique[-1] - unique[0]) / 1e9),
            "median_interval_ms": median * 1000 if median else None,
            "median_hz": 1 / median if median else None,
            "interval_ms": summarize(steps * 1000),
            "gaps_over_1_5x_median": int(gaps.size),
            "largest_gap_ms": float(steps.max() * 1000) if steps.size else None}


def image_gray(message):
    channels = {"mono8": 1, "8UC1": 1, "bgr8": 3, "rgb8": 3,
                "bgra8": 4, "rgba8": 4}.get(message.encoding)
    if channels is None:
        raise ValueError(f"Unsupported image encoding: {message.encoding}")
    pixels = np.frombuffer(message.data, dtype=np.uint8)
    if len(pixels) < message.height * message.step:
        raise ValueError("Truncated image payload")
    rows = pixels[:message.height * message.step].reshape(message.height, message.step)
    visible = rows[:, :message.width * channels]
    if channels == 1:
        return visible.copy()
    image = visible.reshape(message.height, message.width, channels)
    code = {"bgr8": cv2.COLOR_BGR2GRAY, "rgb8": cv2.COLOR_RGB2GRAY,
            "bgra8": cv2.COLOR_BGRA2GRAY, "rgba8": cv2.COLOR_RGBA2GRAY}[message.encoding]
    return cv2.cvtColor(image, code)


class Capture(Node):
    def __init__(self, args):
        super().__init__("decxin_sensor_check")
        self.stamps = {"left": [], "right": [], "imu": []}
        self.pending = {"left": OrderedDict(), "right": OrderedDict()}
        self.pairs = []
        self.paired_stamps = []
        self.last_sample = None
        self.sampling_ns = round(1e9 / args.sample_hz)
        self.max_pairs = args.max_pairs
        self.errors = []
        self.image_info = {}
        self.acceleration = []
        self.gyroscope = []
        reliable = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=30,
                              reliability=ReliabilityPolicy.RELIABLE,
                              durability=DurabilityPolicy.VOLATILE)
        imu_qos = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=2000,
                            reliability=ReliabilityPolicy.RELIABLE,
                            durability=DurabilityPolicy.VOLATILE)
        self.subscriptions_ = [
            self.create_subscription(Image, args.left_topic,
                                     lambda msg: self.image("left", msg), reliable),
            self.create_subscription(Image, args.right_topic,
                                     lambda msg: self.image("right", msg), reliable),
            self.create_subscription(Imu, args.imu_topic, self.imu, imu_qos)]

    def image(self, side, message):
        timestamp = stamp_ns(message)
        self.stamps[side].append(timestamp)
        self.image_info[side] = {"width": message.width, "height": message.height,
                                 "encoding": message.encoding, "step": message.step}
        self.pending[side][timestamp] = message
        other = "right" if side == "left" else "left"
        if timestamp in self.pending[other]:
            pair = {side: self.pending[side].pop(timestamp),
                    other: self.pending[other].pop(timestamp)}
            self.paired_stamps.append(timestamp)
            if len(self.pairs) < self.max_pairs and (
                    self.last_sample is None or timestamp - self.last_sample >= self.sampling_ns):
                try:
                    self.pairs.append((timestamp, image_gray(pair["left"]),
                                       image_gray(pair["right"])))
                    self.last_sample = timestamp
                except ValueError as error:
                    self.errors.append(str(error))
        while len(self.pending[side]) > 30:
            self.pending[side].popitem(last=False)

    def imu(self, message):
        self.stamps["imu"].append(stamp_ns(message))
        self.acceleration.append([message.linear_acceleration.x,
                                  message.linear_acceleration.y,
                                  message.linear_acceleration.z])
        self.gyroscope.append([message.angular_velocity.x,
                               message.angular_velocity.y,
                               message.angular_velocity.z])


def rectification(path):
    storage = cv2.FileStorage(str(path), cv2.FILE_STORAGE_READ)
    if not storage.isOpened():
        raise ValueError(f"Cannot open stereo settings: {path}")
    try:
        width = int(storage.getNode("Camera.width").real())
        height = int(storage.getNode("Camera.height").real())
        if width <= 0 or height <= 0:
            raise ValueError("Calibration must specify Camera.width/height")
        result = {}
        for side in ("LEFT", "RIGHT"):
            matrices = {key: storage.getNode(f"{side}.{key}").mat()
                        for key in ("K", "D", "R", "P")}
            if any(value is None for value in matrices.values()):
                raise ValueError(f"Calibration is missing {side}.K/D/R/P")
            result[side.lower()] = cv2.initUndistortRectifyMap(
                matrices["K"], matrices["D"], matrices["R"], matrices["P"][:, :3],
                (width, height), cv2.CV_32FC1)
        result["size"] = (width, height)
        result["bf"] = -float(storage.getNode("RIGHT.P").mat()[0, 3])
        result["fx"] = float(storage.getNode("LEFT.P").mat()[0, 0])
        return result
    finally:
        storage.release()


def stereo_frame(timestamp, left, right, calibration, extractor, matcher, ratio):
    row = {"stamp_ns": timestamp}
    expected = calibration["size"]
    if (left.shape[1], left.shape[0]) != expected or (
            right.shape[1], right.shape[0]) != expected:
        row["error"] = f"Input shape does not match calibration {expected}"
        return row, None
    keys_l, descriptors_l = extractor.detectAndCompute(left, None)
    keys_r, descriptors_r = extractor.detectAndCompute(right, None)
    row.update({"left_features": len(keys_l), "right_features": len(keys_r),
                "descriptor_matches": 0, "ransac_inliers": 0})
    if descriptors_l is None or descriptors_r is None or min(len(keys_l), len(keys_r)) < 8:
        return row, None
    forward = matcher.knnMatch(descriptors_l, descriptors_r, k=2)
    reverse = matcher.knnMatch(descriptors_r, descriptors_l, k=2)
    reverse_best = {m.queryIdx: m.trainIdx for pair in reverse if len(pair) == 2
                    for m, n in [pair] if m.distance < ratio * n.distance}
    matches = [m for pair in forward if len(pair) == 2 for m, n in [pair]
               if m.distance < ratio * n.distance and reverse_best.get(m.trainIdx) == m.queryIdx]
    row["descriptor_matches"] = len(matches)
    if len(matches) < 8:
        return row, None
    raw_l = np.float32([keys_l[m.queryIdx].pt for m in matches])
    raw_r = np.float32([keys_r[m.trainIdx].pt for m in matches])
    _, inliers = cv2.findFundamentalMat(raw_l, raw_r, cv2.FM_RANSAC, 1.0, 0.999)
    if inliers is None:
        return row, None
    valid = inliers.ravel().astype(bool)
    row["ransac_inliers"] = int(valid.sum())
    if valid.sum() < 8:
        return row, None
    # Map raw correspondences into the calibration's rectified coordinates;
    # inverse-map sampling would introduce extra interpolation uncertainty.
    storage = calibration["matrices"]
    rectified = []
    for side, points in (("left", raw_l[valid]), ("right", raw_r[valid])):
        k, d, r, p = storage[side]
        rectified.append(cv2.undistortPoints(points.reshape(-1, 1, 2), k, d,
                                             R=r, P=p[:, :3]).reshape(-1, 2))
    rect_l, rect_r = rectified
    in_view = ((rect_l[:, 0] >= 0) & (rect_l[:, 0] < expected[0]) &
               (rect_l[:, 1] >= 0) & (rect_l[:, 1] < expected[1]) &
               (rect_r[:, 0] >= 0) & (rect_r[:, 0] < expected[0]) &
               (rect_r[:, 1] >= 0) & (rect_r[:, 1] < expected[1]))
    rect_l, rect_r = rect_l[in_view], rect_r[in_view]
    dy = rect_l[:, 1] - rect_r[:, 1]
    disparity = rect_l[:, 0] - rect_r[:, 0]
    row.update({"in_view_inliers": int(len(dy)), "vertical_signed_px": summarize(dy),
                "vertical_abs_px": summarize(np.abs(dy)), "disparity_px": summarize(disparity),
                "positive_disparity_fraction": float(np.mean(disparity > 0)) if len(dy) else None,
                "row_aligned_fraction_2px": float(np.mean(np.abs(dy) <= 2)) if len(dy) else None})
    return row, (rect_l, rect_r, dy, disparity)


def sample_image(path, left, right, calibration, correspondences):
    path.parent.mkdir(parents=True, exist_ok=True)
    left = cv2.remap(left, *calibration["left"], cv2.INTER_LINEAR)
    right = cv2.remap(right, *calibration["right"], cv2.INTER_LINEAR)
    canvas = cv2.cvtColor(np.hstack((left, right)), cv2.COLOR_GRAY2BGR)
    width = left.shape[1]
    for y in range(32, left.shape[0], 48):
        cv2.line(canvas, (0, y), (canvas.shape[1] - 1, y), (80, 140, 80), 1)
    if correspondences is not None:
        points_l, points_r, dy, disparity = correspondences
        for index in np.linspace(0, max(0, len(points_l) - 1), min(60, len(points_l)), dtype=int):
            p = tuple(np.rint(points_l[index]).astype(int))
            q = tuple(np.rint(points_r[index] + (width, 0)).astype(int))
            color = (0, 220, 0) if abs(dy[index]) <= 2 and disparity[index] > 0 else (0, 0, 240)
            cv2.line(canvas, p, q, color, 1)
            cv2.circle(canvas, p, 3, color, 1)
            cv2.circle(canvas, q, 3, color, 1)
    cv2.putText(canvas, "Rectified L / R; green: |dy|<=2px and positive disparity", (10, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    if not cv2.imwrite(str(path), canvas):
        raise ValueError(f"Could not write sample image: {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--settings", type=Path, default=WORKSPACE / "src/orbslam3_decxin/config/decxin_slam.yaml")
    parser.add_argument("--seconds", type=float, default=12.0)
    parser.add_argument("--sample-hz", type=float, default=2.0)
    parser.add_argument("--max-pairs", type=int, default=30)
    parser.add_argument("--features", type=int, default=2500)
    parser.add_argument("--matcher", choices=("orb", "sift"), default="orb")
    parser.add_argument("--ratio", type=float, default=0.75)
    parser.add_argument("--left-topic", default="/decxin/left/image_raw")
    parser.add_argument("--right-topic", default="/decxin/right/image_raw")
    parser.add_argument("--imu-topic", default="/decxin/imu")
    parser.add_argument("--output", type=Path, default=WORKSPACE / "tests/results/decxin_sensor_health.json")
    parser.add_argument("--sample-png", type=Path, help="Optional rectified correspondence image; no GUI")
    parser.add_argument("--capture-npz", type=Path,
                        help="Save sampled raw grayscale stereo pairs, stamps and IMU data for offline checks")
    parser.add_argument("--capture-only", action="store_true",
                        help="Collect/save timing, IMU summaries and NPZ without descriptor matching")
    args = parser.parse_args()
    if not all(math.isfinite(value) and value > 0 for value in (args.seconds, args.sample_hz)):
        parser.error("--seconds and --sample-hz must be positive finite numbers")
    if args.max_pairs <= 0 or args.features < 8 or not 0 < args.ratio < 1:
        parser.error("--max-pairs must be positive, --features >=8 and 0<--ratio<1")
    calibration = rectification(args.settings)
    storage = cv2.FileStorage(str(args.settings), cv2.FILE_STORAGE_READ)
    try:
        calibration["matrices"] = {side.lower(): [storage.getNode(f"{side}.{key}").mat()
                                                 for key in ("K", "D", "R", "P")]
                                   for side in ("LEFT", "RIGHT")}
    finally:
        storage.release()
    rclpy.init(args=[])
    capture = Capture(args)
    start = time.monotonic()
    print(f"Collecting existing driver topics for {args.seconds:g}s; no hardware or viewer is started.", flush=True)
    try:
        while rclpy.ok() and time.monotonic() - start < args.seconds:
            rclpy.spin_once(capture, timeout_sec=0.05)
    except KeyboardInterrupt:
        pass
    finally:
        elapsed = time.monotonic() - start
        capture.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    report = {"duration_s": elapsed, "settings": str(args.settings.resolve()),
              "image_info": capture.image_info, "errors": capture.errors,
              "timing": {side: cadence(stamps) for side, stamps in capture.stamps.items()},
              "exact_stereo_pairs": len(capture.paired_stamps),
              "sampled_stereo_pairs": len(capture.pairs)}
    if args.capture_npz:
        args.capture_npz.parent.mkdir(parents=True, exist_ok=True)
        if capture.pairs:
            timestamps, left_images, right_images = zip(*capture.pairs)
            left_images, right_images = np.stack(left_images), np.stack(right_images)
        else:
            timestamps = []
            width, height = calibration["size"]
            left_images = right_images = np.empty((0, height, width), dtype=np.uint8)
        with args.capture_npz.open("wb") as target:
            np.savez_compressed(target, left=left_images, right=right_images,
                                stamps_ns=np.asarray(timestamps, dtype=np.int64),
                                left_stamps_ns=np.asarray(capture.stamps["left"], dtype=np.int64),
                                right_stamps_ns=np.asarray(capture.stamps["right"], dtype=np.int64),
                                imu_stamps_ns=np.asarray(capture.stamps["imu"], dtype=np.int64),
                                acceleration_m_s2=np.asarray(capture.acceleration, dtype=float).reshape(-1, 3),
                                angular_velocity_rad_s=np.asarray(capture.gyroscope, dtype=float).reshape(-1, 3),
                                settings_path=np.asarray(str(args.settings.resolve())),
                                settings_text=np.asarray(args.settings.read_text()))
        report["capture_npz"] = str(args.capture_npz.resolve())
        print(f"Saved raw capture: {args.capture_npz}", flush=True)
    imu_vectors = {}
    for name, values in (("acceleration_m_s2", capture.acceleration),
                         ("angular_velocity_rad_s", capture.gyroscope)):
        vectors = np.asarray(values, dtype=float).reshape(-1, 3)
        finite = np.all(np.isfinite(vectors), axis=1)
        imu_vectors[name] = {"nonfinite_samples": int(np.count_nonzero(~finite)),
                             "norm": summarize(np.linalg.norm(vectors[finite], axis=1)),
                             "mean_xyz": vectors[finite].mean(axis=0).tolist() if finite.any() else None,
                             "std_xyz": vectors[finite].std(axis=0).tolist() if finite.any() else None}
    report["imu_values"] = imu_vectors
    if args.capture_only:
        report["stereo"] = {"skipped": True, "reason": "--capture-only"}
        if args.sample_png and capture.pairs:
            _, left, right = capture.pairs[0]
            sample_image(args.sample_png, left, right, calibration, None)
            report["sample_png"] = str(args.sample_png.resolve())
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(json.dumps(report, indent=2, allow_nan=False))
        return 0 if all(capture.stamps.values()) and len(capture.paired_stamps) else 2
    if args.matcher == "sift":
        extractor = cv2.SIFT_create(nfeatures=args.features, contrastThreshold=0.025)
        matcher = cv2.BFMatcher(cv2.NORM_L2)
    else:
        extractor = cv2.ORB_create(nfeatures=args.features, fastThreshold=10)
        matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    rows, residuals, disparities = [], [], []
    best_sample = None
    for timestamp, left, right in capture.pairs:
        row, correspondence = stereo_frame(timestamp, left, right, calibration, extractor, matcher, args.ratio)
        rows.append(row)
        if correspondence is not None:
            residuals.extend(correspondence[2].tolist())
            disparities.extend(correspondence[3].tolist())
            if best_sample is None or len(correspondence[2]) > len(best_sample[2][2]):
                best_sample = (left, right, correspondence)
    dy, disparity = np.asarray(residuals), np.asarray(disparities)
    report["stereo"] = {"method": f"raw {args.matcher.upper()} reciprocal ratio matches; raw fundamental-matrix RANSAC 1px; then calibrated rectification",
                         "ratio": args.ratio, "rectified_bf": calibration["bf"],
                         "rectified_fx": calibration["fx"], "frames": rows,
                         "robust_correspondences": int(dy.size),
                         "vertical_signed_px": summarize(dy), "vertical_abs_px": summarize(np.abs(dy)),
                         "disparity_px": summarize(disparity),
                         "positive_disparity_fraction": float(np.mean(disparity > 0)) if dy.size else None,
                         "row_aligned_fraction_2px": float(np.mean(np.abs(dy) <= 2)) if dy.size else None,
                         "frames_with_at_least_20_in_view_inliers": sum(row.get("in_view_inliers", 0) >= 20 for row in rows)}
    if args.sample_png and capture.pairs:
        if best_sample is None:
            _, left, right = capture.pairs[0]
            best_sample = (left, right, None)
        sample_image(args.sample_png, best_sample[0], best_sample[1], calibration, best_sample[2])
        report["sample_png"] = str(args.sample_png.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    compact = {"output": str(args.output.resolve()), "duration_s": elapsed,
               "timing": report["timing"], "exact_stereo_pairs": report["exact_stereo_pairs"],
               "stereo": {key: value for key, value in report["stereo"].items() if key != "frames"}}
    print(json.dumps(compact, indent=2, allow_nan=False))
    return 0 if all(capture.stamps.values()) and len(capture.paired_stamps) else 2


if __name__ == "__main__":
    raise SystemExit(main())
