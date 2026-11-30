#!/usr/bin/env python3
"""Propose, but never apply, fixed-intrinsic stereo extrinsic refinement.

Consumes raw NPZ captures from check_decxin_sensors.py. Independent descriptor
matches provide correspondences; planar frames are excluded. Rotation and
translation direction are fitted on separate frame groups. Baseline magnitude
comes from the existing calibration and is never inferred from image matches.
An accepted proposal includes rectification and the corresponding camera-to-IMU
transform, for explicit inspection before modifying any settings.
"""
import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares


WORKSPACE = Path(__file__).resolve().parents[1]


def statistics(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not values.size:
        return None
    return {"count": int(values.size), "median": float(np.median(values)),
            "p90": float(np.percentile(values, 90)), "max": float(values.max())}


def rotation_angle(a, b):
    return float(np.linalg.norm(cv2.Rodrigues(a @ b.T)[0]) * 180 / np.pi)


def direction_angle(a, b):
    return float(np.degrees(np.arccos(np.clip(np.dot(a, b) /
                                             (np.linalg.norm(a) * np.linalg.norm(b)), -1, 1))))


def pack(rotation, direction):
    direction = direction / np.linalg.norm(direction)
    return np.r_[cv2.Rodrigues(rotation)[0].ravel(),
                 math.atan2(direction[1], direction[0]),
                 math.atan2(direction[2], np.hypot(direction[0], direction[1]))]


def unpack(parameters):
    rotation = cv2.Rodrigues(parameters[:3])[0]
    azimuth, elevation = parameters[3:]
    direction = np.array([math.cos(azimuth) * math.cos(elevation),
                          math.sin(azimuth) * math.cos(elevation), math.sin(elevation)])
    return rotation, direction


def essential(rotation, direction):
    x, y, z = direction
    return np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]]) @ rotation


def epipolar_error(rotation, direction, points_l, points_r, focal):
    e = essential(rotation, direction)
    l = np.column_stack((points_l, np.ones(len(points_l))))
    r = np.column_stack((points_r, np.ones(len(points_r))))
    line_r, line_l = l @ e.T, r @ e
    numerator = np.sum(r * line_r, axis=1)
    denominator = np.sqrt(np.sum(line_r[:, :2] ** 2 + line_l[:, :2] ** 2, axis=1))
    return numerator / np.maximum(denominator, 1e-12) * focal


def cheirality(rotation, direction, points_l, points_r):
    if not len(points_l):
        return 0.0
    p1 = np.column_stack((np.eye(3), np.zeros(3)))
    p2 = np.column_stack((rotation, direction))
    triangulated = cv2.triangulatePoints(p1, p2, points_l.T, points_r.T)
    xyz = triangulated[:3] / np.where(np.abs(triangulated[3]) > 1e-12,
                                     triangulated[3], np.nan)
    depth_r = (rotation @ xyz + direction[:, None])[2]
    good = np.all(np.isfinite(xyz), axis=0) & (xyz[2] > 0) & (depth_r > 0)
    return float(np.mean(good))


def essential_seeds(points_l, points_r, focal):
    e, mask = cv2.findEssentialMat(points_l, points_r, np.eye(3), cv2.RANSAC,
                                 0.999, 0.8 / focal)
    if e is None or mask is None:
        return []
    valid = mask.ravel().astype(bool)
    seeds = []
    for start in range(0, e.shape[0], 3):
        r1, r2, t = cv2.decomposeEssentialMat(e[start:start + 3])
        poses = [(r, sign * t.ravel()) for r in (r1, r2) for sign in (1, -1)]
        scored = [(cheirality(r, t, points_l[valid], points_r[valid]), r, t)
                  for r, t in poses]
        best = max(scored, key=lambda value: value[0])
        if best[0] >= 0.75:
            seeds.append((best[1], best[2]))
    return seeds


def fit(points_l, points_r, focal, initial, additional_seeds=()):
    seeds = [initial, *additional_seeds, *essential_seeds(points_l, points_r, focal)]
    best = None
    for rotation, direction in seeds[:8]:
        result = least_squares(
            lambda value: epipolar_error(*unpack(value), points_l, points_r, focal),
            pack(rotation, direction), loss="soft_l1", f_scale=0.4,
            max_nfev=250, xtol=1e-10, ftol=1e-10, gtol=1e-10)
        r, t = unpack(result.x)
        if cheirality(r, t, points_l, points_r) < cheirality(r, -t, points_l, points_r):
            t = -t
        residual = np.abs(epipolar_error(r, t, points_l, points_r, focal))
        score = float(np.mean(np.minimum(residual, 2) ** 2))
        if best is None or score < best[0]:
            best = (score, r, t, result)
    return best[1], best[2], {"converged": bool(best[3].success),
                              "evaluations": int(best[3].nfev),
                              "capped_rms_epipolar_px": math.sqrt(best[0])}


def physical_prior_fit(points_l, points_r, focal, original):
    """Keep the known left-to-right baseline direction within 20 degrees."""
    initial = pack(*original)
    lower, upper = initial.copy(), initial.copy()
    lower[:3] -= np.radians(8)
    upper[:3] += np.radians(8)
    lower[3:] -= np.radians(20)
    upper[3:] += np.radians(20)
    result = least_squares(
        lambda value: epipolar_error(*unpack(value), points_l, points_r, focal),
        initial, bounds=(lower, upper), loss="soft_l1", f_scale=0.4, max_nfev=400)
    r, t = unpack(result.x)
    return r, t, {"converged": bool(result.success),
                  "direction_component_bounds_deg": 20,
                  "rotation_component_bounds_deg": 8,
                  "near_parameter_bound": bool(np.any(np.minimum(result.x - lower, upper - result.x) < 1e-4))}


def load_calibration(capture, settings):
    if settings:
        text = settings.read_text()
        origin = str(settings.resolve())
    else:
        text = str(capture["settings_text"])
        origin = "capture settings snapshot"
    storage = cv2.FileStorage(text, cv2.FILE_STORAGE_READ | cv2.FILE_STORAGE_MEMORY)
    if not storage.isOpened():
        raise ValueError("Could not read capture calibration snapshot")
    try:
        data = {side.lower(): [storage.getNode(f"{side}.{key}").mat()
                              for key in ("K", "D", "R", "P")]
                for side in ("LEFT", "RIGHT")}
        if any(value is None for matrices in data.values() for value in matrices):
            raise ValueError("Both cameras require K/D/R/P")
        data["size"] = (int(storage.getNode("Camera.width").real()),
                        int(storage.getNode("Camera.height").real()))
        data["tbc"] = storage.getNode("Tbc").mat().astype(float)
        data["baseline_m"] = -data["right"][3][0, 3] / data["right"][3][0, 0]
        data["focal"] = float(np.mean([data[side][0][i, i]
                                       for side in ("left", "right") for i in (0, 1)]))
        data["source"] = origin
        data["rotation"] = data["right"][2].T @ data["left"][2]
        data["direction"] = data["right"][2].T @ np.array([-1., 0., 0.])
        return data
    finally:
        storage.release()


def swap_intrinsics(calibration):
    """Diagnostic hypothesis: reports assigned raw K/D to the opposite camera."""
    for index in (0, 1):
        calibration["left"][index], calibration["right"][index] = (
            calibration["right"][index], calibration["left"][index])


def correspondences(left, right, calibration, extractor, matcher, ratio):
    kl, dl = extractor.detectAndCompute(left, None)
    kr, dr = extractor.detectAndCompute(right, None)
    details = {"left_features": len(kl), "right_features": len(kr)}
    if dl is None or dr is None or min(len(kl), len(kr)) < 8:
        details.update({"matches": 0, "reason": "Too few descriptor features"})
        return details, None
    backward = {m.queryIdx: m.trainIdx for pair in matcher.knnMatch(dr, dl, k=2)
                if len(pair) == 2 for m, n in [pair] if m.distance < ratio * n.distance}
    matches = [m for pair in matcher.knnMatch(dl, dr, k=2) if len(pair) == 2
               for m, n in [pair] if m.distance < ratio * n.distance and
               backward.get(m.trainIdx) == m.queryIdx]
    raw_l = np.float64([kl[m.queryIdx].pt for m in matches]).reshape(-1, 2)
    raw_r = np.float64([kr[m.trainIdx].pt for m in matches]).reshape(-1, 2)
    details["matches"] = len(matches)
    if len(matches) < 30:
        details["reason"] = "Fewer than 30 reciprocal matches"
        return details, None
    norm_l = cv2.undistortPoints(raw_l[:, None], *calibration["left"][:2]).reshape(-1, 2)
    norm_r = cv2.undistortPoints(raw_r[:, None], *calibration["right"][:2]).reshape(-1, 2)
    fundamental, mask = cv2.findFundamentalMat(norm_l, norm_r, cv2.FM_RANSAC,
                                              1.0 / calibration["focal"], 0.999)
    if mask is None:
        details["reason"] = "No robust fundamental matrix"
        return details, None
    valid = mask.ravel().astype(bool)
    if fundamental is not None and fundamental.shape == (3, 3):
        singular = np.linalg.svd(fundamental, compute_uv=False)
        details["calibrated_fundamental_singular_value_ratio"] = float(singular[0] / singular[1])
    raw_l, raw_r = raw_l[valid], raw_r[valid]
    norm_l, norm_r = norm_l[valid], norm_r[valid]
    details["fundamental_inliers"] = int(valid.sum())
    h, homography_mask = cv2.findHomography(norm_l, norm_r, cv2.RANSAC,
                                          1.0 / calibration["focal"])
    planar_fraction = float(np.mean(homography_mask)) if homography_mask is not None else 0.0
    details["homography_inlier_fraction"] = planar_fraction
    details["planar_degenerate"] = planar_fraction >= 0.9
    details["usable"] = len(norm_l) >= 40 and not details["planar_degenerate"]
    if not details["usable"]:
        details["reason"] = "Planar correspondence degeneracy" if details["planar_degenerate"] else "Fewer than 40 robust matches"
    return details, (raw_l, raw_r, norm_l, norm_r)


def rectification(calibration, rotation, direction):
    kl, dl = calibration["left"][:2]
    kr, dr = calibration["right"][:2]
    r1, r2, p1, p2, q, roi1, roi2 = cv2.stereoRectify(
        kl, dl, kr, dr, calibration["size"], rotation,
        direction * calibration["baseline_m"], flags=cv2.CALIB_ZERO_DISPARITY, alpha=0)
    return r1, r2, p1, p2, roi1, roi2


def geometry_metrics(frames, calibration, rotation, direction, rectified):
    r1, r2, p1, p2 = rectified[:4]
    errors, vertical, disparity, positive_depth = [], [], [], []
    for frame in frames:
        raw_l, raw_r, norm_l, norm_r = frame["points"]
        errors.extend(epipolar_error(rotation, direction, norm_l, norm_r, calibration["focal"]))
        pts_l = cv2.undistortPoints(raw_l[:, None], *calibration["left"][:2], R=r1, P=p1[:, :3]).reshape(-1, 2)
        pts_r = cv2.undistortPoints(raw_r[:, None], *calibration["right"][:2], R=r2, P=p2[:, :3]).reshape(-1, 2)
        vertical.extend(pts_l[:, 1] - pts_r[:, 1])
        disparity.extend(pts_l[:, 0] - pts_r[:, 0])
        positive_depth.append(cheirality(rotation, direction, norm_l, norm_r))
    disparity, vertical = np.asarray(disparity), np.asarray(vertical)
    positive = disparity > 0
    depths = -float(p2[0, 3]) / disparity[positive] if positive.any() else np.array([])
    return {"correspondences": len(errors), "epipolar_abs_px": statistics(np.abs(errors)),
            "vertical_signed_px": statistics(vertical), "vertical_abs_px": statistics(np.abs(vertical)),
            "disparity_px": statistics(disparity),
            "positive_disparity_fraction": float(np.mean(disparity > 0)) if disparity.size else None,
            "row_aligned_fraction_2px": float(np.mean(np.abs(vertical) <= 2)) if vertical.size else None,
            "inferred_depth_m": statistics(depths),
            "positive_depth_fraction_per_frame": statistics(positive_depth),
            "positive_depth_fraction_min": min(positive_depth) if positive_depth else None}


def pool(frames, limit=300):
    left, right = [], []
    for frame in frames:
        nl, nr = frame["points"][2:]
        indices = np.linspace(0, len(nl) - 1, min(len(nl), limit), dtype=int)
        left.append(nl[indices]); right.append(nr[indices])
    return np.concatenate(left), np.concatenate(right)


def proposal(calibration, rotation, direction, rectified):
    rl, rr, pl, pr, roi_l, roi_r = rectified
    old_raw_from_rect = np.eye(4)
    old_raw_from_rect[:3, :3] = calibration["left"][2]
    raw_to_body = calibration["tbc"] @ old_raw_from_rect
    new_rect_to_raw = np.eye(4)
    new_rect_to_raw[:3, :3] = rl.T
    tbc = raw_to_body @ new_rect_to_raw
    return {"raw_left_to_right_rotation": rotation.tolist(),
            "raw_left_to_right_translation_m": (direction * calibration["baseline_m"]).tolist(),
            "baseline_m_preserved": calibration["baseline_m"],
            "LEFT.K": calibration["left"][0].tolist(), "LEFT.D": calibration["left"][1].tolist(),
            "RIGHT.K": calibration["right"][0].tolist(), "RIGHT.D": calibration["right"][1].tolist(),
            "LEFT.R": rl.tolist(), "RIGHT.R": rr.tolist(),
            "LEFT.P": pl.tolist(), "RIGHT.P": pr.tolist(), "Tbc": tbc.tolist(),
            "Camera.fx": float(pl[0, 0]), "Camera.fy": float(pl[1, 1]),
            "Camera.cx": float(pl[0, 2]), "Camera.cy": float(pl[1, 2]),
            "Camera.bf": float(-pr[0, 3]), "valid_roi_left": list(roi_l),
            "valid_roi_right": list(roi_r)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--settings", type=Path, help="Override captured settings snapshot")
    parser.add_argument("--output", type=Path, default=WORKSPACE / "tests/results/decxin_stereo_refinement.json")
    parser.add_argument("--features", type=int, default=4000)
    parser.add_argument("--ratio", type=float, default=0.7)
    parser.add_argument("--validate-capture", type=Path,
                        help="Additional independent capture used only for candidate validation")
    parser.add_argument("--swap-intrinsics", action="store_true",
                        help="Test opposite-camera K/D assignments without changing any calibration files")
    args = parser.parse_args()
    if args.features < 40 or not 0 < args.ratio < 1:
        parser.error("--features must be >=40 and 0<--ratio<1")
    capture = np.load(args.capture, allow_pickle=False)
    calibration = load_calibration(capture, args.settings)
    if args.swap_intrinsics:
        swap_intrinsics(calibration)
    left, right, timestamps = capture["left"], capture["right"], capture["stamps_ns"]
    if left.shape != right.shape or len(left) != len(timestamps):
        raise ValueError("Capture requires equally sized raw left/right arrays and timestamps")
    extractor = cv2.SIFT_create(nfeatures=args.features, contrastThreshold=0.025)
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    rows, frames = [], []
    imu_t = capture["imu_stamps_ns"]
    gyro = capture["angular_velocity_rad_s"]
    for index, (timestamp, image_l, image_r) in enumerate(zip(timestamps, left, right)):
        row, points = correspondences(image_l, image_r, calibration, extractor, matcher, args.ratio)
        row.update({"index": index, "stamp_ns": int(timestamp)})
        near = np.abs(imu_t - timestamp) <= 25_000_000
        row["gyro_norm_rad_s"] = float(np.mean(np.linalg.norm(gyro[near], axis=1))) if near.any() else None
        if points is not None:
            frame = {"index": index, "points": points, "row": row}
            original_rect = (calibration["left"][2], calibration["right"][2],
                             calibration["left"][3], calibration["right"][3])
            row["original"] = geometry_metrics([frame], calibration, calibration["rotation"],
                                                calibration["direction"], original_rect)
            if row.get("usable"):
                frames.append(frame)
        rows.append(row)
        print(f"Frame {index}: {row.get('fundamental_inliers', 0)} robust matches; "
              f"homography fraction={row.get('homography_inlier_fraction', 0):.2f}; usable={row.get('usable', False)}", flush=True)
    report = {"capture": str(args.capture.resolve()), "calibration_source": calibration["source"],
              "fixed_intrinsics": True, "baseline_m_preserved": calibration["baseline_m"],
              "swapped_raw_intrinsic_assignments": args.swap_intrinsics,
              "independent_metric_depth_validation": False,
              "validation_scope": "Stereo image geometry; alternate intrinsic assignments require independent metric-depth verification",
              "frames": rows, "usable_frames": len(frames), "proposal": None, "accepted": False,
              "criteria_failures": []}
    gyro_pairs = [(row["gyro_norm_rad_s"], row["original"]["vertical_abs_px"]["median"])
                  for row in rows if row.get("gyro_norm_rad_s") is not None and
                  row.get("original", {}).get("vertical_abs_px") is not None]
    if len(gyro_pairs) > 3 and np.std(np.asarray(gyro_pairs)[:, 0]) > 1e-4 and np.std(np.asarray(gyro_pairs)[:, 1]) > 1e-4:
        report["original_error_gyro_correlation"] = float(np.corrcoef(np.asarray(gyro_pairs).T)[0, 1])
    if len(frames) < 6:
        report["criteria_failures"].append("Need at least 6 frames with nonplanar robust correspondences")
    else:
        train, heldout = frames[::2], frames[1::2]
        points_l, points_r = pool(train)
        validation_l, validation_r = pool(heldout)
        original = (calibration["rotation"], calibration["direction"])
        prior_r, prior_t, prior_details = physical_prior_fit(points_l, points_r, calibration["focal"], original)
        prior_rect = rectification(calibration, prior_r, prior_t)
        report["physical_prior_fit"] = {
            "constraints": prior_details, "rotation_change_deg": rotation_angle(prior_r, original[0]),
            "translation_direction_change_deg": direction_angle(prior_t, original[1]),
            "raw_left_to_right_rotation": prior_r.tolist(), "translation_direction": prior_t.tolist(),
            "heldout": geometry_metrics(heldout, calibration, prior_r, prior_t, prior_rect)}
        fitted_r, fitted_t, fit_details = fit(points_l, points_r, calibration["focal"], original)
        held_r, held_t, held_details = fit(validation_l, validation_r, calibration["focal"], original,
                                         [(fitted_r, fitted_t)])
        rectified = rectification(calibration, fitted_r, fitted_t)
        report.update({"training_frame_indices": [x["index"] for x in train],
                       "heldout_frame_indices": [x["index"] for x in heldout],
                       "fit": fit_details, "heldout_independent_fit": held_details,
                       "fit_vs_heldout_rotation_deg": rotation_angle(fitted_r, held_r),
                       "fit_vs_heldout_translation_direction_deg": direction_angle(fitted_t, held_t),
                       "rotation_change_deg": rotation_angle(fitted_r, original[0]),
                       "translation_direction_change_deg": direction_angle(fitted_t, original[1]),
                       "training": geometry_metrics(train, calibration, fitted_r, fitted_t, rectified),
                       "heldout": geometry_metrics(heldout, calibration, fitted_r, fitted_t, rectified),
                       "original_heldout": geometry_metrics(heldout, calibration, *original, original_rect)})
        per_frame_angles_r, per_frame_angles_t = [], []
        for frame in frames:
            nl, nr = pool([frame])
            r, t, details = fit(nl, nr, calibration["focal"], (fitted_r, fitted_t))
            row = frame["row"]
            row["candidate"] = geometry_metrics([frame], calibration, fitted_r, fitted_t, rectified)
            row["independent_fit_rotation_delta_deg"] = rotation_angle(r, fitted_r)
            row["independent_fit_direction_delta_deg"] = direction_angle(t, fitted_t)
            row["independent_fit"] = details
            per_frame_angles_r.append(row["independent_fit_rotation_delta_deg"])
            per_frame_angles_t.append(row["independent_fit_direction_delta_deg"])
        report["per_frame_rotation_consistency_deg"] = statistics(per_frame_angles_r)
        report["per_frame_translation_direction_consistency_deg"] = statistics(per_frame_angles_t)
        width, height = calibration["size"]
        raw_train = np.concatenate([frame["points"][0] for frame in train])
        coverage = np.ptp(raw_train, axis=0) / [width, height]
        report["training_raw_image_coverage_xy"] = coverage.tolist()
        validation = report["heldout"]
        checks = [
            (len(points_l) >= 400 and len(validation_l) >= 400, "Need at least 400 correspondences in each independent frame group"),
            (coverage[0] >= 0.55 and coverage[1] >= 0.5, "Insufficient image coverage to distinguish fixed-intrinsic errors"),
            (fit_details["converged"] and held_details["converged"], "Independent fits did not converge"),
            (float(rectified[3][0, 3]) < 0 and abs(float(rectified[3][1, 3])) < 1e-6,
             "Candidate conflicts with the known horizontal left-to-right baseline order"),
            (float(rectified[2][0, 0]) <= calibration["focal"] * 3,
             "Candidate rectification loses excessive field of view (>3x raw focal length)"),
            (report["fit_vs_heldout_rotation_deg"] <= 0.5, "Training/held-out rotation differs by >0.5 degrees"),
            (report["fit_vs_heldout_translation_direction_deg"] <= 10, "Training/held-out translation direction differs by >10 degrees"),
            (validation["epipolar_abs_px"]["median"] <= 0.4 and validation["epipolar_abs_px"]["p90"] <= 1.0,
             "Held-out normalized epipolar error exceeds 0.4px median or 1.0px p90"),
            (validation["vertical_abs_px"]["median"] <= 0.75 and validation["vertical_abs_px"]["p90"] <= 2.0,
             "Held-out rectified row error exceeds 0.75px median or 2.0px p90"),
            (validation["positive_disparity_fraction"] >= 0.95 and validation["positive_depth_fraction_min"] >= 0.90,
             "Insufficient positive disparities or per-frame positive-depth support"),
            (report["per_frame_rotation_consistency_deg"]["p90"] <= 1.0,
             "Per-frame fitted rotations vary by >1 degree; investigate sensor synchronization/intrinsics"),
            (report["per_frame_translation_direction_consistency_deg"]["p90"] <= 15,
             "Per-frame translation directions vary by >15 degrees; parallax/calibration is insufficient"),
            (validation["vertical_abs_px"]["median"] < report["original_heldout"]["vertical_abs_px"]["median"] * 0.7,
             "Candidate does not improve held-out median row error by at least 30%")]
        report["criteria_failures"].extend(reason for passed, reason in checks if not passed)
        report["candidate_geometry_for_review"] = proposal(calibration, fitted_r, fitted_t, rectified)
        if args.validate_capture:
            external = np.load(args.validate_capture, allow_pickle=False)
            external_cal = load_calibration(external, args.settings)
            if args.swap_intrinsics:
                swap_intrinsics(external_cal)
            same_intrinsics = all(np.allclose(calibration[side][index], external_cal[side][index], atol=1e-9)
                                  for side in ("left", "right") for index in (0, 1))
            external_frames, external_rows = [], []
            for index, (image_l, image_r) in enumerate(zip(external["left"], external["right"])):
                row, points = correspondences(image_l, image_r, calibration, extractor, matcher, args.ratio)
                row["index"] = index
                if points is not None and row.get("usable"):
                    frame = {"points": points, "index": index}
                    row["candidate"] = geometry_metrics([frame], calibration, fitted_r, fitted_t, rectified)
                    external_frames.append(frame)
                external_rows.append(row)
            report["external_validation"] = {
                "capture": str(args.validate_capture.resolve()), "same_intrinsics": same_intrinsics,
                "usable_frames": len(external_frames), "frames": external_rows}
            if external_frames:
                external_metrics = geometry_metrics(external_frames, calibration, fitted_r, fitted_t, rectified)
                report["external_validation"]["candidate"] = external_metrics
                report["external_validation"]["original"] = geometry_metrics(external_frames, calibration, *original, original_rect)
                report["external_validation"]["physical_prior"] = geometry_metrics(external_frames, calibration, prior_r, prior_t, prior_rect)
                if (not same_intrinsics or len(external_frames) < 6 or
                        external_metrics["vertical_abs_px"]["median"] > 0.75 or
                        external_metrics["vertical_abs_px"]["p90"] > 2 or
                        external_metrics["positive_disparity_fraction"] < 0.95):
                    report["criteria_failures"].append("Candidate fails independent capture validation")
            else:
                report["criteria_failures"].append("Independent validation capture has no usable nonplanar frames")
        report["accepted"] = not report["criteria_failures"]
        if report["accepted"]:
            report["proposal"] = report["candidate_geometry_for_review"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    summary = {key: value for key, value in report.items()
               if key not in ("frames", "proposal", "candidate_geometry_for_review", "external_validation")}
    if "external_validation" in report:
        summary["external_validation"] = {key: value for key, value in report["external_validation"].items()
                                           if key != "frames"}
    print(json.dumps(summary, indent=2))
    print(f"Report written to {args.output}; no calibration files changed.")
    return 0 if report["accepted"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
