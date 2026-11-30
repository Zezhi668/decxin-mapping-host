#!/usr/bin/env python3
"""Validate a fixed DECXIN candidate on excluded motion data.

This tool never optimizes calibration, bias, timing or scale on its holdout.
Only the nuisance camera poses are solved against the measured AprilGrid.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sqlite3
import struct

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
import yaml

from calibrate_decxin_aprilgrid import extract, residuals, target_points

POSE_SOLVER_VERSION = "planar_ippe_consensus_lm_v1"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def recorded_header_span(bag):
    """Use original sensor headers, matching the prepared Kalibr bag clock."""
    meta = yaml.safe_load((bag / "metadata.yaml").read_text())["rosbag2_bagfile_information"]
    first, last = None, None
    for name in meta["relative_file_paths"]:
        with sqlite3.connect((bag / name).as_uri() + "?mode=ro", uri=True) as db:
            for prefix, in db.execute("SELECT substr(data,1,12) FROM messages WHERE topic_id IN "
                                     "(SELECT id FROM topics WHERE name IN "
                                     "('/decxin/left/image_raw','/decxin/right/image_raw','/decxin/imu'))"):
                sec, ns = struct.unpack_from("<iI", prefix, 4)
                stamp = sec * 1_000_000_000 + ns
                first = stamp if first is None else min(first, stamp)
                last = stamp if last is None else max(last, stamp)
    if first is None or first >= last:
        raise ValueError("Holdout recording has insufficient original sensor timestamps")
    return first, last


def holdout_window(bag, selected, from_seconds, to_seconds, fit_metadata):
    """Require explicit successful-fit evidence for a temporal split of one bag."""
    bounded = from_seconds is not None or to_seconds is not None
    if bounded and not (from_seconds is not None and to_seconds is not None
                        and math.isfinite(from_seconds) and math.isfinite(to_seconds)
                        and 0 <= from_seconds < to_seconds):
        raise ValueError("Holdout bounds require finite 0 <= --from-seconds < --to-seconds")
    shared = bag in selected.values()
    if shared and (not bounded or fit_metadata is None):
        raise ValueError("A selected fitting bag requires explicit temporal bounds and --fit-metadata")
    origin, last = recorded_header_span(bag)
    lower = origin if not bounded else origin + round(from_seconds * 1e9)
    upper = last if not bounded else origin + round(to_seconds * 1e9)
    if lower > last or upper > last:
        raise ValueError("Requested holdout interval exceeds the original sensor recording")
    report = {"kind": "temporal_holdout" if shared else "independent_recording",
              "independent_recording": not shared,
              "from_seconds": from_seconds, "to_seconds": to_seconds,
              "reference": "seconds relative to earliest original sensor header in the bag",
              "bag_first_header_ns": origin, "first_allowed_header_ns": lower,
              "last_allowed_header_ns": upper, "fit_exclusion_header_ns": None}
    if shared:
        if bag != selected.get("inertial"):
            raise ValueError("Temporal validation is supported only for the selected inertial recording")
        metadata = json.loads(fit_metadata.read_text())
        window = metadata.get("fit_window", {})
        if metadata.get("exit_status") != 0 or not window:
            raise ValueError("Temporal holdout requires a successful fit with recorded fitting bounds")
        if (Path(window.get("source_bag", "")).resolve() != bag
                or window.get("bag_first_header_ns") != origin):
            raise ValueError("Fit metadata does not identify the same original sensor recording")
        preparation = fit_metadata.parent / "preparation.json"
        if not preparation.is_file() or sha(preparation) != window.get("preparation_sha256"):
            raise ValueError("Fit preparation provenance is missing or has changed")
        fit_start, fit_end = window["exclusion_start_header_ns"], window["exclusion_end_header_ns"]
        if not (lower > fit_end or upper < fit_start):
            raise ValueError("Requested temporal holdout overlaps the actual Kalibr fitting window")
        report.update(fit_exclusion_header_ns=[fit_start, fit_end],
                      fit_metadata=str(fit_metadata), fit_metadata_sha256=sha(fit_metadata))
    return report


def statistics(values):
    values = np.asarray(values, float)
    if not values.size:
        return None
    return {"count": int(values.size), "median": float(np.median(values)),
            "p90": float(np.percentile(values, 90)),
            "p95": float(np.percentile(values, 95)), "mean": float(np.mean(values)),
            "rms": float(np.sqrt(np.mean(values ** 2))), "max": float(values.max())}


def imu_header_stamps(bag):
    """Read the original integer header stamps without floating epoch rounding."""
    meta = yaml.safe_load((bag / "metadata.yaml").read_text())["rosbag2_bagfile_information"]
    stamps = []
    for name in meta["relative_file_paths"]:
        with sqlite3.connect((bag / name).as_uri() + "?mode=ro", uri=True) as db:
            tid = db.execute("SELECT id FROM topics WHERE name='/decxin/imu'").fetchone()[0]
            for prefix, in db.execute("SELECT substr(data,1,12) FROM messages WHERE topic_id=? ORDER BY timestamp", (tid,)):
                seconds, ns = struct.unpack_from("<iI", prefix, 4)
                stamps.append(seconds * 1_000_000_000 + ns)
    stamps = np.asarray(stamps, dtype=np.int64)
    if len(stamps) < 2 or np.any(np.diff(stamps) <= 0):
        raise ValueError("Holdout IMU header timestamps are insufficient or not increasing")
    return stamps


def require_usable_imu(samples, source, stationary=False):
    if len(samples) < 20 or not np.all(np.isfinite(samples)):
        raise ValueError(f"Insufficient or non-finite IMU samples in {source}")
    sentinel = (np.all(np.isclose(samples[:, 1:4], -.035 * np.pi / 180,
                                  rtol=0, atol=1e-10), axis=1)
                & np.all(np.isclose(samples[:, 4:7], -.122 * .001 * 9.80665,
                                    rtol=0, atol=1e-10), axis=1))
    if np.any(sentinel):
        raise ValueError(f"IMU validation blocked: {int(sentinel.sum())}/{len(samples)} samples in {source} "
                         "have the invalid all-six raw -1 sensor signature")
    median_accel = float(np.median(np.linalg.norm(samples[:, 4:7], axis=1)))
    low, high = (8., 12.) if stationary else (1., 100.)
    if not low <= median_accel <= high:
        raise ValueError(f"IMU validation blocked: median acceleration norm {median_accel:.6g} m/s² "
                         f"in {source} is outside [{low}, {high}]")


def read_imu_only(bag):
    """Cheap preflight before decoding any camera images."""
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import Imu
    meta = yaml.safe_load((bag / "metadata.yaml").read_text())["rosbag2_bagfile_information"]
    rows = []
    for name in meta["relative_file_paths"]:
        with sqlite3.connect((bag / name).as_uri() + "?mode=ro", uri=True) as db:
            tid = db.execute("SELECT id FROM topics WHERE name='/decxin/imu'").fetchone()[0]
            for data, in db.execute("SELECT data FROM messages WHERE topic_id=? ORDER BY timestamp", (tid,)):
                m = deserialize_message(data, Imu)
                rows.append([m.header.stamp.sec + m.header.stamp.nanosec / 1e9,
                             m.angular_velocity.x, m.angular_velocity.y, m.angular_velocity.z,
                             m.linear_acceleration.x, m.linear_acceleration.y, m.linear_acceleration.z])
    return np.asarray(rows)


def load_observations(session, bag, output, hz):
    target = json.loads((session / "target.json").read_text())
    cache = output / f"{bag.name}_observations.json"
    expected = hashlib.sha256(json.dumps(target, sort_keys=True).encode()).hexdigest()
    report = json.loads(cache.read_text()) if cache.exists() else None
    if not (report and report.get("target_sha256") == expected
            and report.get("bag") == str(bag) and report.get("selected_hz") == hz):
        require_usable_imu(read_imu_only(bag), bag)
        report = extract(bag, output, target, hz)
    else:
        require_usable_imu(np.load(output / f"{bag.name}_imu.npz")["samples"], bag)
    stampfile = output / "imu_header_stamps_ns.npz"
    if not stampfile.exists():
        np.savez_compressed(stampfile, stamps_ns=imu_header_stamps(bag))
    return report, target


def solve_planar_target_pose(xyz, uv, k, d):
    """Solve planar target poses without relying on RANSAC's returned inlier IDs.

    OpenCV's generic minimal PnP RANSAC can reject an accurately observed plane.
    IPPE supplies both planar hypotheses; RANSAC remains an outlier fallback.
    Every hypothesis faces the same pixel, consensus and cheirality gates.
    """
    xyz, uv = np.asarray(xyz, np.float64), np.asarray(uv, np.float64)
    hypotheses = []
    try:
        result = cv2.solvePnPGeneric(xyz, uv, k, d, flags=cv2.SOLVEPNP_IPPE)
        if result[0]:
            hypotheses.extend(("IPPE", rv, tv) for rv, tv in zip(result[1], result[2]))
    except cv2.error:
        pass
    try:
        ok, rv, tv, _ = cv2.solvePnPRansac(xyz, uv, k, d, iterationsCount=100,
                                         reprojectionError=1.5, confidence=.999,
                                         flags=cv2.SOLVEPNP_ITERATIVE)
        if ok:
            hypotheses.append(("RANSAC_ITERATIVE", rv, tv))
    except cv2.error:
        pass
    best, rejection = None, "pnp_or_inliers"
    for initialization, rv, tv in hypotheses:
        if not np.all(np.isfinite(rv)) or not np.all(np.isfinite(tv)):
            continue
        try:
            previous = None
            for _ in range(4):
                projected = cv2.projectPoints(xyz, rv, tv, k, d)[0].reshape(-1, 2)
                use = np.flatnonzero(np.linalg.norm(projected - uv, axis=1) <= 1.5)
                if len(use) < 16:
                    break
                if previous is not None and np.array_equal(use, previous):
                    break
                rv, tv = cv2.solvePnPRefineLM(xyz[use], uv[use], k, d, rv.copy(), tv.copy())
                previous = use
            # Recompute consensus after the final refinement, including newly
            # consistent points and excluding points that moved over threshold.
            projected = cv2.projectPoints(xyz, rv, tv, k, d)[0].reshape(-1, 2)
            errors = np.linalg.norm(projected - uv, axis=1)
            use = np.flatnonzero(errors <= 1.5)
            if len(use) < 16:
                continue
            rms = float(np.sqrt(np.mean(errors[use] ** 2)))
            if not np.isfinite(rms) or rms > 1.:
                rejection = "reprojection_rms_above_1_px"
                continue
            rcw = cv2.Rodrigues(rv)[0]
            if not np.all(np.isfinite(rcw)) or not np.all(np.isfinite(tv)):
                continue
            if np.any((xyz @ rcw.T + tv.ravel())[:, 2] <= 0):
                rejection = "negative_depth"
                continue
            candidate = {"R_camera_world": rcw, "translation": tv.ravel(),
                         "rms": rms, "inliers": use, "initialization": initialization}
            if best is None or (len(use), -rms) > (len(best["inliers"]), -best["rms"]):
                best = candidate
        except cv2.error:
            continue
    return best, rejection if best is None else None


def extract_poses(observations, target, modelpath, output):
    provenance = {"observations_sha256": sha(output / f"{Path(observations['bag']).name}_observations.json"),
                  "stereo_model_sha256": sha(modelpath),
                  "holdout_window": observations.get("holdout_window"),
                  "pose_solver_version": POSE_SOLVER_VERSION,
                  "target_sha256": hashlib.sha256(json.dumps(target, sort_keys=True).encode()).hexdigest()}
    posefile = output / "visual_poses.npz"
    metafile = output / "visual_pose_provenance.json"
    if posefile.exists() and metafile.exists():
        metadata = json.loads(metafile.read_text())
        if metadata["inputs"] == provenance:
            return np.load(posefile), metadata
    model = np.load(modelpath)
    k, d = model["left_K"], model["left_D"]
    definitions = target_points(target)
    poses = []
    rejection = {"fewer_than_4_tags": 0, "pnp_or_inliers": 0,
                 "reprojection_rms_above_1_px": 0, "negative_depth": 0}
    initializations = {}
    cv2.setRNGSeed(731)
    for row in observations["observations"]:
        ids = sorted(row["left"], key=int)
        if len(ids) < 4:
            rejection["fewer_than_4_tags"] += 1
            continue
        xyz = np.concatenate([definitions[int(i)] for i in ids])
        uv = np.concatenate([row["left"][i] for i in ids]).astype(np.float32)
        pose, reason = solve_planar_target_pose(xyz, uv, k, d)
        if pose is None:
            rejection[reason] += 1
            continue
        rcw, tv = pose["R_camera_world"], pose["translation"]
        initializations[pose["initialization"]] = initializations.get(pose["initialization"], 0) + 1
        poses.append((row["timestamp_ns"], rcw.T, -rcw.T @ tv, pose["rms"], len(pose["inliers"])))
    if len(poses) < 20:
        raise ValueError(f"Only {len(poses)} qualified target poses in holdout")
    np.savez_compressed(posefile, stamps_ns=np.array([p[0] for p in poses], dtype=np.int64),
                        R_world_camera=np.array([p[1] for p in poses]),
                        positions_world=np.array([p[2] for p in poses]),
                        reprojection_rms=np.array([p[3] for p in poses]),
                        inliers=np.array([p[4] for p in poses]))
    metadata = {"inputs": provenance, "camera_poses": len(poses), "rejected_poses": rejection,
                "pose_initializations": initializations,
                "method": "Fixed-intrinsic planar IPPE hypotheses plus PnP RANSAC fallback, LM nuisance pose refinement: >=4 tags, >=16 recomputed 1.5px consensus inliers, <=1px RMS, positive depth",
                "calibration_parameters_optimized_on_holdout": False}
    metafile.write_text(json.dumps(metadata, indent=2) + "\n")
    return np.load(posefile), metadata


def integrate(time, omega, start, end, bias):
    """Right-compose body-frame midpoint increments on SO(3)."""
    if start < time[0] or end > time[-1] or start >= end:
        raise ValueError("Integration endpoints are outside original IMU coverage")
    ts = np.r_[start, time[(time > start) & (time < end)], end]
    velocity = np.column_stack([np.interp(ts, time, omega[:, j]) for j in range(3)]) - bias
    increments = Rotation.from_rotvec(.5 * (velocity[:-1] + velocity[1:]) * np.diff(ts)[:, None]).as_quat()
    x = y = z = 0.
    s = 1.
    for u, v, w, c in increments:
        x, y, z, s = (s*u+x*c+y*w-z*v, s*v-x*w+y*c+z*u,
                      s*w+x*v-y*u+z*c, s*c-x*u-y*v-z*w)
    return Rotation.from_quat([x, y, z, s]).as_matrix()


def settings(path):
    if path.name.endswith("camchain-imucam.yaml"):
        camera = yaml.safe_load(path.read_text())["cam0"]
        rbc = np.linalg.inv(np.asarray(camera["T_cam_imu"]))[:3, :3]
        shift = float(camera["timeshift_cam_imu"])
        convention = "R_body_from_raw_camera = inverse(T_cam_imu).R"
    else:
        storage = cv2.FileStorage(str(path), cv2.FILE_STORAGE_READ)
        if not storage.isOpened():
            raise ValueError(f"Cannot open candidate {path}")
        # ORB Tbc maps the *rectified* left eye; PnP uses raw camera coordinates.
        rbc = storage.getNode("Tbc").mat()[:3, :3] @ storage.getNode("LEFT.R").mat()
        shift = float(storage.getNode("Camera.timeshift").real())
        storage.release()
        convention = "R_body_from_raw_camera = Tbc.R @ LEFT.R"
    if not np.isfinite(shift) or not np.allclose(rbc.T @ rbc, np.eye(3), atol=2e-5):
        raise ValueError("Invalid fixed candidate rotation or shift")
    return rbc, shift, convention


def evaluate(path, stamps, rotations, imu_stamps, imu, stationary, window=None):
    rbc, shift, convention = settings(path)
    origin = int(imu_stamps[0])
    time = (imu_stamps - origin).astype(float) / 1e9
    pt = (stamps - origin).astype(float) / 1e9
    dt = np.diff(pt)
    relative = rotations[:-1].transpose(0, 2, 1) @ rotations[1:]
    vectors = Rotation.from_matrix(relative).as_rotvec()
    rates = vectors / dt[:, None]
    speed = np.linalg.norm(rates, axis=1)
    eligible = (dt > .04) & (dt < .15) & (speed > .1) & (speed < 5.)
    outside = gaps = excluded_window = 0
    indexes = []
    interval_gaps = []
    for i in np.flatnonzero(eligible):
        a, b = pt[i] + shift, pt[i + 1] + shift
        if a < time[0] or b > time[-1]:
            outside += 1
            continue
        first = max(0, np.searchsorted(time, a, side="right") - 1)
        last = min(len(time) - 1, np.searchsorted(time, b, side="left"))
        # Endpoint interpolation also consumes the surrounding IMU samples.
        # They must remain excluded from fitting, even after candidate time shift.
        if window is not None:
            lower, upper = window["first_allowed_header_ns"], window["last_allowed_header_ns"]
            bracket_start, bracket_end = int(imu_stamps[first]), int(imu_stamps[last])
            exclusion = window["fit_exclusion_header_ns"]
            if (bracket_start < lower or bracket_end > upper
                    or (exclusion and not (bracket_start > exclusion[1] or bracket_end < exclusion[0]))):
                excluded_window += 1
                continue
        gap = np.diff(time[first:last + 1]).max()
        if gap > .020:
            gaps += 1
            continue
        indexes.append(i)
        interval_gaps.append(gap)
    if len(indexes) < 15:
        raise ValueError(f"Only {len(indexes)} qualified SO(3) holdout intervals for {path}")
    indexes = np.asarray(indexes)
    singular = np.linalg.svd(rates[indexes], compute_uv=False)
    result = {"settings": str(path), "sha256": sha(path), "raw_camera_rotation_conversion": convention,
              "R_body_from_raw_camera": rbc.tolist(), "camera_to_imu_shift_s": shift,
              "qualified_rotation_intervals": len(indexes), "outside_imu_coverage_intervals": outside,
              "excluded_outside_holdout_window_intervals": excluded_window,
              "excluded_imu_gap_above_20ms_intervals": gaps,
              "used_pose_interval_indices": indexes.tolist(),
              "maximum_used_interval_imu_gap_ms": float(max(interval_gaps) * 1000),
              "visual_angular_rate_norm_rad_s": statistics(speed[indexes]),
              "angular_rate_axis_rms_rad_s": np.sqrt(np.mean(rates[indexes] ** 2, axis=0)).tolist(),
              "angular_excitation_singular_values": singular.tolist(),
              "angular_excitation_singular_value_ratios": (singular / singular[0]).tolist(),
              "three_axis_excitation_diagnostic": bool(singular[1] / singular[0] > .2 and singular[2] / singular[0] > .05),
              "bias_modes": {}}
    for mode, bias in [("zero", np.zeros(3)), ("independent_stationary_mean", stationary)]:
        angle_errors, rate_errors = [], []
        for i in indexes:
            delta_body = integrate(time, imu[:, 1:4], pt[i] + shift, pt[i + 1] + shift, bias)
            delta_camera = rbc.T @ delta_body @ rbc
            error = Rotation.from_matrix(relative[i].T @ delta_camera).magnitude()
            angle_errors.append(np.degrees(error))
            rate_errors.append(error / dt[i])
        result["bias_modes"][mode] = {"gyro_bias_rad_s": bias.tolist(),
                                      "angle_error_deg": statistics(angle_errors),
                                      "rate_equivalent_error_rad_s": statistics(rate_errors)}
    return result


def driver_provenance(bag):
    path = bag / "decxin/driver_parameters.yaml"
    tree = yaml.safe_load(path.read_text())
    parameters = next(value["ros__parameters"] for value in tree.values() if "ros__parameters" in value)
    keys = ["crop_code_width", "output_width", "output_height", "imu_gyro_dps_per_lsb",
            "imu_accel_mg_per_lsb", "imu_conversion_version", "device_id", "video_info_index"]
    return {"path": str(path), "sha256": sha(path), "parameters": {k: parameters.get(k) for k in keys}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", type=Path, required=True)
    parser.add_argument("--holdout-bag", type=Path, required=True)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--hz", type=float, default=12.)
    parser.add_argument("--from-seconds", type=float)
    parser.add_argument("--to-seconds", type=float)
    parser.add_argument("--fit-metadata", type=Path,
                        help="Successful fit_exit.json; required for temporal holdout from the fitting bag")
    parser.add_argument("--extract-only", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    session, bag = args.session.resolve(), args.holdout_bag.resolve()
    selection = json.loads((session / "calibration_selection.json").read_text())
    selected = {name: Path(row["bag"]).resolve() for name, row in selection["runs"].items()}
    try:
        window = holdout_window(bag, selected, args.from_seconds, args.to_seconds,
                                args.fit_metadata.resolve() if args.fit_metadata else None)
    except (ValueError, KeyError) as error:
        parser.error(str(error))
    suffix = (f"_{window['first_allowed_header_ns']}_{window['last_allowed_header_ns']}"
              if args.from_seconds is not None else "")
    output = session / "calibration" / f"holdout_{bag.name}{suffix}"
    output.mkdir(parents=True, exist_ok=True)
    observations, target = load_observations(session, bag, output, args.hz)
    observations = {**observations, "holdout_window": window,
                    "observations": [row for row in observations["observations"]
                                     if window["first_allowed_header_ns"] <= row["timestamp_ns"]
                                     <= window["last_allowed_header_ns"]]}
    if args.extract_only:
        print(json.dumps({"holdout": str(bag), "output": str(output),
                          "validation_window": window,
                          "selected_pairs": len(observations["observations"]),
                          "imu_samples": observations["imu_samples"]}), flush=True)
        return
    if not args.candidate:
        parser.error("--candidate is required unless --extract-only")
    if not window["independent_recording"] and args.candidate.name.endswith("camchain-imucam.yaml"):
        metadata = json.loads(args.fit_metadata.read_text())
        expected = metadata.get("output_calibration_sha256", {}).get(args.candidate.name)
        if not expected or sha(args.candidate) != expected:
            parser.error("Candidate calibration does not match the successful fitting metadata")
    modelpath = session / "calibration/stereo_model.npz"
    poses, posemeta = extract_poses(observations, target, modelpath, output)
    imu = np.load(output / f"{bag.name}_imu.npz")["samples"]
    imu_stamps = np.load(output / "imu_header_stamps_ns.npz")["stamps_ns"]
    if len(imu) != len(imu_stamps) or np.max(abs(imu[:, 0] - imu_stamps / 1e9)) > 1e-6:
        raise ValueError("Original IMU header stamps do not match extracted samples")
    stationary_path = session / "calibration" / f"{selected['stationary'].name}_imu.npz"
    still = np.load(stationary_path)["samples"]
    require_usable_imu(still, stationary_path, stationary=True)
    bias = still[:, 1:4].mean(axis=0)
    variants = {"candidate": evaluate(args.candidate.resolve(), poses["stamps_ns"],
                                      poses["R_world_camera"], imu_stamps, imu, bias, window)}
    if args.baseline:
        variants["previous"] = evaluate(args.baseline.resolve(), poses["stamps_ns"],
                                        poses["R_world_camera"], imu_stamps, imu, bias, window)
    provenance = {name: driver_provenance(path) for name, path in {"holdout": bag, **selected}.items()}
    same_parameters = all(p["parameters"] == provenance["holdout"]["parameters"] for p in provenance.values())
    # Check the fixed stereo model only on the excluded observations.
    definitions, rows = target_points(target), []
    for row in observations["observations"]:
        ids = sorted(set(row["left"]) & set(row["right"]), key=int)
        if len(ids) >= 4:
            rows.append((np.concatenate([definitions[int(i)] for i in ids]).astype(np.float32),
                         np.concatenate([row["left"][i] for i in ids]).astype(np.float32),
                         np.concatenate([row["right"][i] for i in ids]).astype(np.float32)))
    stereo = None
    if rows:
        model = np.load(modelpath)
        selected_rows = [rows[i] for i in np.unique(np.linspace(0, len(rows)-1, min(120, len(rows))).astype(int))]
        fixed = {"left": {"K": model["left_K"], "D": model["left_D"]},
                 "right": {"K": model["right_K"], "D": model["right_D"]},
                 "R": model["R"], "T": model["T"]}
        stereo = {"views": len(selected_rows), "fixed_model": True,
                  **residuals(fixed, *[[row[j] for row in selected_rows] for j in range(3)])}
    held_imu = imu[(imu_stamps >= window["first_allowed_header_ns"])
                   & (imu_stamps <= window["last_allowed_header_ns"])]
    out = {"holdout_bag": str(bag), "fitting_recordings": {k: str(v) for k, v in selected.items()},
           "independent_recording": window["independent_recording"], "validation_window": window,
           "calibration_parameters_optimized_on_holdout": False,
           "time_convention": "t_imu = original_camera_header + candidate_shift; raw IMU headers are never shifted",
           "method": "True SO(3) right-composed trapezoidal gyro increments compared to consecutive fixed-intrinsic AprilGrid PnP rotations",
           "camera_pose_provenance": posemeta,
           "qualified_camera_pose_count": len(poses["stamps_ns"]),
           "target_reprojection_rms_px": statistics(poses["reprojection_rms"]),
           "holdout_stereo": stereo,
           "holdout_gyro_norm_rad_s": statistics(np.linalg.norm(held_imu[:, 1:4], axis=1)),
           "holdout_acceleration_norm_m_s2": statistics(np.linalg.norm(held_imu[:, 4:7], axis=1)),
           "holdout_acceleration_axis_std_m_s2": held_imu[:, 4:7].std(axis=0).tolist(),
           "stationary_bias_source": {"path": str(stationary_path), "sha256": sha(stationary_path),
                                      "samples": len(still), "mean_gyro_rad_s": bias.tolist(),
                                      "gyro_axis_std_rad_s": still[:, 1:4].std(axis=0).tolist(),
                                      "acceleration_norm_m_s2": statistics(np.linalg.norm(still[:, 4:7], axis=1))},
           "recorded_driver_provenance": provenance, "recorded_driver_parameters_match": same_parameters,
           "variants": variants,
           "limitations": ["No extrinsics, time shift, gyro gain or holdout bias are fitted by this validation.",
                           "Stationary mean bias comes only from the separately selected newest still recording.",
                           "Per-frame PnP solves nuisance target poses with the candidate stereo intrinsics fixed.",
                           "Focus, temperature and automatic exposure are not logged; matching driver metadata cannot prove they were identical.",
                           "This validates relative rotation, extrinsic rotation and timing consistency, not independent mapping accuracy.",
                           "There is no independent accelerometer, gravity-vector or lever-arm ground truth in this test.",
                           "IMU scale, intrinsic misalignment, long-term noise and random walk are not newly validated."]}
    if not window["independent_recording"]:
        out["limitations"].append("Temporal holdout from the same recording; this is not an independent capture or session.")
    destination = output / "HoldoutValidation.json"
    destination.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({"report": str(destination), "qualified_camera_pose_count": out["qualified_camera_pose_count"],
                      "holdout_stereo": stereo, "recorded_driver_parameters_match": same_parameters,
                      "variants": {key: {k: v[k] for k in ("qualified_rotation_intervals", "camera_to_imu_shift_s",
                                                           "angular_excitation_singular_value_ratios", "bias_modes")}
                                   for key, v in variants.items()}}, indent=2), flush=True)


if __name__ == "__main__":
    main()
