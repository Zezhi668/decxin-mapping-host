#!/usr/bin/env python3
"""Review saved exact stereo pairs and align numeric image quality with tracking.

Brightness and Laplacian variance depend on the scene, texture, gain, scale and
exposure. This report supplies measurements, not a universal blur classification.
The image-to-IMU shift is read only from settings_text stored inside the capture.
No camera, configuration, capture or tracking file is modified.
"""
import argparse
import csv
import json
import os
from pathlib import Path

os.environ["OPENCV_OPENCL_RUNTIME"] = "disabled"
import cv2
import numpy as np


TRACKING_FIELDS = ("state", "stereo_depths", "tracked_inliers", "reset_pending")
MAX_CONTACT_PAIRS = 16


def read_health(path):
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"timestamp", *TRACKING_FIELDS}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Tracking CSV lacks columns: {', '.join(sorted(missing))}")
        rows = [{key: float(value) for key, value in row.items()} for row in reader]
    if not rows:
        raise ValueError("Tracking CSV contains no frames")
    values = np.asarray([[row[key] for key in required] for row in rows])
    if not np.all(np.isfinite(values)):
        raise ValueError("Tracking timestamps or required diagnostics are non-finite")
    # The CSV records epoch seconds with microsecond precision. Integer
    # differences avoid losing additional precision when subtracting epochs.
    stamps = np.asarray([round(row["timestamp"] * 1e9) for row in rows], np.int64)
    if np.any(np.diff(stamps) < 0):
        raise ValueError("Tracking timestamps are not chronological")
    return rows, stamps


def captured_shift(settings_text):
    storage = cv2.FileStorage(settings_text, cv2.FILE_STORAGE_READ | cv2.FILE_STORAGE_MEMORY)
    if not storage.isOpened():
        raise ValueError("Cannot parse captured settings_text")
    try:
        node = storage.getNode("Camera.timeshift")
        if node.empty():
            raise ValueError("Captured settings_text lacks Camera.timeshift")
        shift = float(node.real())
    finally:
        storage.release()
    if not np.isfinite(shift):
        raise ValueError("Captured Camera.timeshift is non-finite")
    return shift


def nearest_indices(ordered_stamps, queries):
    following = np.searchsorted(ordered_stamps, queries)
    following = np.clip(following, 0, len(ordered_stamps) - 1)
    previous = np.maximum(following - 1, 0)
    # Prefer the preceding row on an exact tie.
    return np.where(np.abs(queries - ordered_stamps[previous]) <=
                    np.abs(ordered_stamps[following] - queries), previous, following)


def image_quality(gray):
    return {"brightness_mean": float(np.mean(gray)),
            "brightness_p10": float(np.percentile(gray, 10)),
            "brightness_p90": float(np.percentile(gray, 90)),
            "dark_fraction_below_20": float(np.mean(gray < 20)),
            "clipped_fraction_above_235": float(np.mean(gray > 235)),
            "gray_std": float(np.std(gray)),
            "laplacian_variance": float(cv2.Laplacian(gray, cv2.CV_64F, ksize=1,
                borderType=cv2.BORDER_REFLECT_101).var())}


def tracking_details(row, index, image_stamp):
    delta_ns = int(image_stamp) - round(row["timestamp"] * 1e9)
    return {"row_index": int(index), "csv_line": int(index) + 2,
            "timestamp": row["timestamp"],
            **{key: int(row[key]) for key in TRACKING_FIELDS},
            "distance_ms": abs(delta_ns) / 1e6,
            "image_minus_tracking_ms": delta_ns / 1e6}


def contact_selection(image_stamps, health_stamps, rows, nearest_health):
    bad = np.asarray([row["state"] != 2 or bool(row["reset_pending"]) for row in rows])
    failure_rows = np.flatnonzero(bad)
    candidates = {}
    if failure_rows.size:
        # One raw pair per failure row, then deduplicate pairs. Retain the
        # closest failing row as the caption target for each selected pair.
        for row_index, image_index in zip(failure_rows,
                nearest_indices(image_stamps, health_stamps[failure_rows])):
            distance = abs(int(image_stamps[image_index]) - int(health_stamps[row_index]))
            if int(image_index) not in candidates or distance < candidates[int(image_index)][0]:
                candidates[int(image_index)] = (distance, int(row_index))
    failures = sorted(candidates)
    if len(failures) > MAX_CONTACT_PAIRS - 1:
        # Preserve examples across the entire run, including the final failure.
        keep = np.rint(np.linspace(0, len(failures) - 1, MAX_CONTACT_PAIRS - 1)).astype(int)
        failures = [failures[index] for index in keep]
    selected = [{"frame_index": index, "role": "nearest_failure",
                 "target_tracking": tracking_details(rows[candidates[index][1]],
                      candidates[index][1], image_stamps[index])} for index in failures]
    healthy = [index for index, row_index in enumerate(nearest_health)
               if not bad[row_index] and index not in failures]
    if healthy:
        targets = health_stamps[failure_rows] if failure_rows.size else health_stamps[:1]
        target_indices = nearest_indices(targets, image_stamps[healthy])
        distances = np.abs(image_stamps[healthy] - targets[target_indices])
        index = int(healthy[int(np.argmin(distances))])
        row_index = int(nearest_health[index])
        selected.append({"frame_index": index, "role": "closest_healthy_reference",
                         "target_tracking": tracking_details(rows[row_index], row_index, image_stamps[index])})
    return sorted(selected, key=lambda item: item["frame_index"])


def contact_sheet(path, left, right, report):
    selected = report["contact_sheet_pairs"]
    if not selected:
        raise ValueError("No captured pair is available for the contact sheet")
    eye_width = 256
    eye_height = max(1, round(left.shape[1] * eye_width / left.shape[2]))
    tile_width, tile_height = 2 * eye_width, eye_height + 98
    columns = min(4, len(selected))
    canvas = np.full(((len(selected) + columns - 1) // columns * tile_height,
                      columns * tile_width, 3), 245, np.uint8)
    for slot, item in enumerate(selected):
        index = item["frame_index"]
        frame = report["frames"][index]
        tile = np.full((tile_height, tile_width, 3), 245, np.uint8)
        pair = np.hstack([cv2.resize(eye[index], (eye_width, eye_height),
                                    interpolation=cv2.INTER_AREA) for eye in (left, right)])
        tile[:eye_height] = cv2.cvtColor(pair, cv2.COLOR_GRAY2BGR)
        target, tracking = item["target_tracking"], frame["nearest_tracking"]
        lines = [f"Pair {index} | {item['role']} | t={frame['seconds_from_capture_start']:.3f}s",
                 f"Target state {target['state']} reset {target['reset_pending']} gap {target['distance_ms']:.2f}ms",
                 f"Nearest state {tracking['state']} depth {tracking['stereo_depths']} inliers {tracking['tracked_inliers']}"]
        for side in ("left", "right"):
            quality = frame[side]
            lines.append(f"{side[0].upper()}: mean {quality['brightness_mean']:.1f} std {quality['gray_std']:.1f} "
                         f"LapVar {quality['laplacian_variance']:.1f} dark {quality['dark_fraction_below_20'] * 100:.1f}% "
                         f"clip {quality['clipped_fraction_above_235'] * 100:.1f}%")
        for line, text in enumerate(lines):
            cv2.putText(tile, text, (5, eye_height + 15 + line * 17),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.36, (20, 20, 20), 1, cv2.LINE_AA)
        y, x = divmod(slot, columns)
        canvas[y * tile_height:(y + 1) * tile_height,
               x * tile_width:(x + 1) * tile_width] = tile
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), canvas):
        raise ValueError(f"Cannot write contact sheet: {path}")


def review(capture_path, health_path, sample_path=None):
    rows, health_stamps = read_health(health_path)
    with np.load(capture_path, allow_pickle=False) as capture:
        required = {"left", "right", "stamps_ns", "settings_text"}
        missing = required - set(capture.files)
        if missing:
            raise ValueError(f"Capture lacks arrays: {', '.join(sorted(missing))}")
        left, right, raw_stamps = capture["left"], capture["right"], capture["stamps_ns"]
        if left.dtype != np.uint8 or right.dtype != np.uint8 or left.ndim != 3 or right.shape != left.shape:
            raise ValueError("Capture must contain equally sized uint8 grayscale stereo arrays [N,H,W]")
        if not len(left) or not all(left.shape[1:]) or raw_stamps.shape != (len(left),):
            raise ValueError("Capture contains no exact pairs or mismatched stamps_ns")
        if not np.issubdtype(raw_stamps.dtype, np.integer) or np.any(np.diff(raw_stamps) <= 0):
            raise ValueError("Capture stamps_ns must contain chronological unique integer timestamps")
        saved_text = capture["settings_text"]
        if saved_text.size != 1 or saved_text.dtype.kind != "U":
            raise ValueError("Captured settings_text must contain one Unicode string")
        shift = captured_shift(str(saved_text.item()))
        image_stamps = raw_stamps.astype(np.int64) + round(shift * 1e9)
        nearest_health = nearest_indices(health_stamps, image_stamps)
        overlap = bool(image_stamps[-1] >= health_stamps[0] and image_stamps[0] <= health_stamps[-1])
        report = {"capture": str(capture_path.resolve()), "health": str(health_path.resolve()),
                  "pair_count": len(left), "tracking_row_count": len(rows),
                  "camera_to_imu_shift_s": shift, "shift_source": "immutable NPZ settings_text",
                  "alignment": "raw stamp_ns + captured Camera.timeshift; nearest CSV timestamp",
                  "health_timestamp_overlap": overlap,
                  "interpretation": "Numeric scene-dependent measurements only; no universal blurry classification. "
                  "Nearest-row distances must be checked before associating image quality with tracking failure.",
                  "metrics": {"dark_fraction": "gray < 20", "clipped_fraction": "gray > 235",
                              "laplacian_variance": "raw grayscale CV_64F Laplacian, ksize=1, BORDER_REFLECT_101"},
                  "frames": []}
        if not overlap:
            report["alignment_warning"] = "Capture and tracking CSV have no timestamp overlap; nearest rows do not establish matching frames."
        for index, (first, second, stamp, row_index) in enumerate(zip(left, right, image_stamps, nearest_health)):
            report["frames"].append({"frame_index": index, "raw_stamp_ns": int(raw_stamps[index]),
                "shifted_stamp_ns": int(stamp),
                "seconds_from_capture_start": (int(raw_stamps[index]) - int(raw_stamps[0])) / 1e9,
                "left": image_quality(first), "right": image_quality(second),
                "nearest_tracking": tracking_details(rows[row_index], row_index, stamp)})
        distances = [frame["nearest_tracking"]["distance_ms"] for frame in report["frames"]]
        report["nearest_tracking_distance_ms"] = {"median": float(np.median(distances)), "max": float(np.max(distances))}
        report["contact_sheet_pairs"] = contact_selection(image_stamps, health_stamps, rows, nearest_health)
        if sample_path:
            contact_sheet(sample_path, left, right, report)
            report["sample_png"] = str(sample_path.resolve())
        return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--health", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--sample-png", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    inputs = {args.capture.resolve(), args.health.resolve()}
    outputs = [path.resolve() for path in (args.output, args.sample_png) if path]
    if inputs.intersection(outputs) or len(set(outputs)) != len(outputs):
        parser.error("Output paths must differ from input files and from each other")
    try:
        report = review(args.capture, args.health, args.sample_png)
    except (ValueError, OSError, cv2.error) as error:
        parser.exit(2, f"Image quality review failed: {error}\n")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        compact = {key: value for key, value in report.items() if key != "frames"}
        compact["output"] = str(args.output.resolve())
        print(json.dumps(compact, indent=2, allow_nan=False))
    else:
        print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
