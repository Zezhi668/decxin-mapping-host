#!/usr/bin/env python3
"""Offline camera/IMU rotation and timing diagnostic; never changes settings.

Stereo depth and temporal SIFT/PnP estimate raw-camera relative rotations.
These are compared with the integrated gyro using the configured raw-camera
to IMU rotation. A grid of shifts and a separate rotation alignment expose
consistency and excitation; sparse/old IMU gaps prevent a strong timing claim.
"""
import argparse
import json
import math
import os
from pathlib import Path

os.environ["OPENCV_OPENCL_RUNTIME"] = "disabled"
import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def angle(a, b):
    return float(np.degrees(np.linalg.norm(cv2.Rodrigues(a @ b.T)[0])))


def summary(values):
    values = np.asarray(values, float)
    if not values.size:
        return None
    return {"count": len(values), "median": float(np.median(values)),
            "p90": float(np.percentile(values, 90)), "rms": float(np.sqrt(np.mean(values ** 2))),
            "max": float(np.max(values))}


def mutual_matches(matcher, first, second):
    if first is None or second is None or min(len(first), len(second)) < 2:
        return []
    reverse = {m.queryIdx: m.trainIdx for pair in matcher.knnMatch(second, first, k=2)
               if len(pair) == 2 for m, n in [pair] if m.distance < 0.75 * n.distance}
    return [m for pair in matcher.knnMatch(first, second, k=2) if len(pair) == 2
            for m, n in [pair] if m.distance < 0.75 * n.distance and reverse.get(m.trainIdx) == m.queryIdx]


def image_rotations(archive, settings):
    storage = cv2.FileStorage(str(settings), cv2.FILE_STORAGE_READ)
    matrices = {side: {key: storage.getNode(f"{side}.{key}").mat() for key in ("K", "D", "R", "P")}
                for side in ("LEFT", "RIGHT")}
    raw_to_body = storage.getNode("Tbc").mat()[:3, :3] @ matrices["LEFT"]["R"]
    shift = float(storage.getNode("Camera.timeshift").real())
    storage.release()
    left, right = matrices["LEFT"], matrices["RIGHT"]
    rig_rotation = right["R"].T @ left["R"]
    rig_translation = right["R"].T @ np.array([[right["P"][0, 3] / right["P"][0, 0]], [0], [0]])
    stereo_left = np.column_stack((np.eye(3), np.zeros(3)))
    stereo_right = np.column_stack((rig_rotation, rig_translation))
    detector = cv2.SIFT_create(nfeatures=3500)
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    features = [detector.detectAndCompute(image, None) for image in archive["left"]]
    rows = []
    cv2.setRNGSeed(1708)
    for index in range(len(features) - 1):
        previous_keys, previous_desc = features[index]
        current_keys, current_desc = features[index + 1]
        right_keys, right_desc = detector.detectAndCompute(archive["right"][index], None)
        stereo = mutual_matches(matcher, previous_desc, right_desc)
        temporal = mutual_matches(matcher, previous_desc, current_desc)
        if len(stereo) < 20 or len(temporal) < 20:
            rows.append({"pair": index, "accepted": False, "reason": "too few matches"})
            continue
        raw_l = np.asarray([previous_keys[m.queryIdx].pt for m in stereo], np.float64)
        raw_r = np.asarray([right_keys[m.trainIdx].pt for m in stereo], np.float64)
        norm_l = cv2.undistortPoints(raw_l.reshape(-1, 1, 2), left["K"], left["D"]).reshape(-1, 2)
        norm_r = cv2.undistortPoints(raw_r.reshape(-1, 1, 2), right["K"], right["D"]).reshape(-1, 2)
        rect_l = cv2.undistortPoints(raw_l.reshape(-1, 1, 2), left["K"], left["D"], R=left["R"], P=left["P"]).reshape(-1, 2)
        rect_r = cv2.undistortPoints(raw_r.reshape(-1, 1, 2), right["K"], right["D"], R=right["R"], P=right["P"]).reshape(-1, 2)
        homogeneous = cv2.triangulatePoints(stereo_left, stereo_right, norm_l.T, norm_r.T)
        xyz = (homogeneous[:3] / homogeneous[3]).T
        valid = (np.abs(rect_l[:, 1] - rect_r[:, 1]) < 1.5) & (rect_l[:, 0] - rect_r[:, 0] > 1) & \
                np.all(np.isfinite(xyz), axis=1) & (xyz[:, 2] > 0.15) & (xyz[:, 2] < 20)
        objects = {m.queryIdx: point for m, point, keep in zip(stereo, xyz, valid) if keep}
        matched = [m for m in temporal if m.queryIdx in objects]
        if len(matched) < 20:
            rows.append({"pair": index, "accepted": False, "reason": "too few reliable stereo-temporal tracks"})
            continue
        object_points = np.asarray([objects[m.queryIdx] for m in matched], np.float64)
        image_points = np.asarray([current_keys[m.trainIdx].pt for m in matched], np.float64)
        ok, rv, tv, inliers = cv2.solvePnPRansac(object_points, image_points, left["K"], left["D"],
                          iterationsCount=300, reprojectionError=1.5, confidence=0.999, flags=cv2.SOLVEPNP_EPNP)
        if not ok or inliers is None or len(inliers) < 25:
            rows.append({"pair": index, "accepted": False, "reason": "PnP lacks inliers"})
            continue
        indices = inliers.ravel()
        rv, tv = cv2.solvePnPRefineLM(object_points[indices], image_points[indices], left["K"], left["D"], rv, tv)
        projected = cv2.projectPoints(object_points[indices], rv, tv, left["K"], left["D"])[0].reshape(-1, 2)
        errors = np.linalg.norm(projected - image_points[indices], axis=1)
        prior = np.asarray([previous_keys[m.queryIdx].pt for m in matched], np.float64)
        norm_prior = cv2.undistortPoints(prior.reshape(-1, 1, 2), left["K"], left["D"]).reshape(-1, 2)
        norm_current = cv2.undistortPoints(image_points.reshape(-1, 1, 2), left["K"], left["D"]).reshape(-1, 2)
        essential, mask = cv2.findEssentialMat(norm_prior, norm_current, np.eye(3), cv2.RANSAC, 0.999, 0.002)
        essential_difference = None
        if essential is not None and essential.shape == (3, 3):
            recovered, other_rotation, _, _ = cv2.recoverPose(essential, norm_prior, norm_current, np.eye(3), mask=mask)
            if recovered >= 25:
                essential_difference = angle(cv2.Rodrigues(rv)[0], other_rotation)
        accepted = len(indices) / len(matched) >= 0.35 and np.percentile(errors, 90) < 1.5 and \
                   (essential_difference is None or essential_difference < 2.0)
        row = {"pair": index, "accepted": bool(accepted), "tracks": len(matched), "inliers": len(indices),
               "visual_rotation_deg": float(np.degrees(np.linalg.norm(rv))), "rotation_vector_raw_camera": rv.ravel().tolist(),
               "translation_raw_camera_m": tv.ravel().tolist(), "reprojection_px": summary(errors),
               "essential_rotation_difference_deg": essential_difference}
        rows.append(row)
        print(f"pair {index}: inliers {len(indices)}/{len(matched)}, rotation {row['visual_rotation_deg']:.2f}deg, accepted={accepted}", flush=True)
    return rows, raw_to_body, shift


def integrated_gyro(stamps_ns, angular_velocity, bias):
    origin = int(stamps_ns[0])
    times = (stamps_ns - origin).astype(float) / 1e9
    velocity = angular_velocity - bias
    orientations = [np.eye(3)]
    for index, dt in enumerate(np.diff(times)):
        increment = cv2.Rodrigues((velocity[index] + velocity[index + 1]) * dt * 0.5)[0]
        orientations.append(orientations[-1] @ increment)
    return Slerp(times, Rotation.from_matrix(np.asarray(orientations))), origin, times


def compare(rows, image_stamps, imu_stamps, angular_velocity, raw_to_body, configured_shift, bias):
    good = [row for row in rows if row["accepted"] and row["visual_rotation_deg"] > 1.0]
    if len(good) < 4:
        return {"usable_intervals": len(good), "observable": False, "reason": "fewer than4 reliable rotating intervals"}
    interpolation, origin, imu_times = integrated_gyro(imu_stamps, angular_velocity, bias)
    indices = np.asarray([row["pair"] for row in good])
    camera_times = (image_stamps - origin).astype(float) / 1e9
    visual = np.asarray([row["rotation_vector_raw_camera"] for row in good])
    visual_matrices = Rotation.from_rotvec(visual).as_matrix()
    _, singular, _ = np.linalg.svd(visual, full_matrices=False)
    fully_excited = singular[1] / singular[0] > 0.20 and singular[2] / singular[0] > 0.05
    profile = []
    for shift in np.unique(np.r_[np.linspace(-0.10, 0.10, 201), configured_shift]):
        starts, ends = camera_times[indices] + shift, camera_times[indices + 1] + shift
        if starts.min() < imu_times[0] or ends.max() > imu_times[-1]:
            continue
        first, last = interpolation(starts).as_matrix(), interpolation(ends).as_matrix()
        gyro_matrices = np.transpose(last, (0, 2, 1)) @ first
        gyro_vectors = Rotation.from_matrix(gyro_matrices).as_rotvec()
        predicted = raw_to_body @ visual_matrices @ raw_to_body.T
        residual = Rotation.from_matrix(predicted @ np.transpose(gyro_matrices, (0, 2, 1))).magnitude() * 180 / np.pi
        fitted, _ = Rotation.align_vectors(gyro_vectors, visual)
        fit_prediction = fitted.as_matrix() @ visual_matrices @ fitted.as_matrix().T
        fit_residual = Rotation.from_matrix(fit_prediction @ np.transpose(gyro_matrices, (0, 2, 1))).magnitude() * 180 / np.pi
        profile.append({"shift_s": float(shift), "configured_rotation_errors_deg": summary(residual),
                        "fitted_rotation_errors_deg": summary(fit_residual),
                        "fitted_raw_camera_to_imu": fitted.as_matrix().tolist(),
                        "fitted_rotation_change_deg": angle(fitted.as_matrix(), raw_to_body)})
    if not profile:
        return {"usable_intervals": len(good), "observable": False, "reason": "IMU history does not cover selected intervals"}
    configured = min(profile, key=lambda row: abs(row["shift_s"] - configured_shift))
    best = min(profile, key=lambda row: row["configured_rotation_errors_deg"]["median"])
    best_fit = min(profile, key=lambda row: row["fitted_rotation_errors_deg"]["median"])
    steps = np.diff(imu_times)
    gappy_intervals = []
    for index in indices:
        inside = (imu_times[:-1] >= camera_times[index] + configured_shift) & \
                 (imu_times[1:] <= camera_times[index + 1] + configured_shift)
        gappy_intervals.append(float(np.max(steps[inside])) if np.any(inside) else None)
    return {"usable_intervals": len(good), "used_pair_indices": indices.tolist(),
            "visual_rotation_singular_values": singular.tolist(), "three_axis_excitation": bool(fully_excited),
            "configured_shift_s": configured_shift, "configured_shift_result": configured,
            "best_grid_shift_fixed_rotation": best, "best_grid_shift_fitted_rotation": best_fit,
            "selected_interval_max_imu_gaps_ms": [value * 1000 if value is not None else None for value in gappy_intervals],
            "gyro_bias_subtracted_rad_s": bias.tolist(), "shift_profile": profile,
            "observable": bool(fully_excited),
            "interpretation": "diagnostic estimates only; gap interpolation, visual pose errors and limited time samples constrain timing confidence"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--settings", type=Path, required=True)
    parser.add_argument("--stationary-bias-capture", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    with np.load(args.capture, allow_pickle=False) as archive:
        rows, raw_to_body, configured_shift = image_rotations(archive, args.settings)
        bias = np.zeros(3)
        if args.stationary_bias_capture:
            with np.load(args.stationary_bias_capture, allow_pickle=False) as stationary:
                bias = np.median(stationary["angular_velocity_rad_s"], axis=0)
        report = {"capture": str(args.capture.resolve()), "settings": str(args.settings.resolve()),
                  "raw_camera_to_imu_rotation": raw_to_body.tolist(), "visual_intervals": rows,
                  "comparison": compare(rows, archive["stamps_ns"], archive["imu_stamps_ns"],
                       archive["angular_velocity_rad_s"], raw_to_body, configured_shift, bias),
                  "configuration_changed": False}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    compact = dict(report["comparison"])
    compact.pop("shift_profile", None)
    print(json.dumps(compact, indent=2), flush=True)


if __name__ == "__main__":
    main()
