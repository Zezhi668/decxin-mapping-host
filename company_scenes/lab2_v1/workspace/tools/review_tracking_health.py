#!/usr/bin/env python3
"""Report sustained map tracking from TrackingHealth.csv, rather than node startup."""
import argparse
import csv
import json
import math
from pathlib import Path


def review(path):
    with path.open() as stream:
        rows = [{key: float(value) for key, value in row.items()}
                for row in csv.DictReader(stream)]
    if not rows:
        raise ValueError(f"No tracking frames in {path}")
    best = 0.0
    start = None
    last = None
    identity = None
    identities = set()
    valid = []
    for row in rows:
        key = (int(row["map_id"]), int(row["init_kf_id"]))
        if row["keyframes"]:
            identities.add(key)
        good = row["state"] == 2 and not row["reset_pending"] and row["keyframes"] > 0
        if good:
            valid.append(row)
            if start is None or key != identity or row["timestamp"] - last > 0.3:
                start = row["timestamp"]
            best = max(best, row["timestamp"] - start)
            identity = key
            last = row["timestamp"]
        else:
            start = None
    span = rows[-1]["timestamp"] - rows[0]["timestamp"]
    final = rows[-1]
    result = {
        "frames": len(rows), "duration_s": span,
        "mean_tracking_hz": (len(rows) - 1) / span if span > 0 else 0,
        "ok_fraction": len(valid) / len(rows),
        "longest_same_map_tracking_s": best,
        "map_initializations": len(identities),
        "max_keyframes": max(row["keyframes"] for row in rows),
        "max_map_points": max(row["map_points"] for row in rows),
        "max_imu_gap_ms": max(row["max_imu_gap"] for row in rows) * 1000,
        "final_map": {key: final[key] for key in (
            "map_id", "init_kf_id", "state", "keyframes", "map_points",
            "stereo_depths", "tracked_inliers", "imu_initialized", "imu_ba1", "imu_ba2")},
    }
    trajectory = path.parent / "CameraTrajectory.txt"
    if trajectory.is_file():
        positions = []
        for line in trajectory.read_text().splitlines():
            fields = line.split()
            if len(fields) == 8:
                positions.append(tuple(float(value) for value in fields[1:4]))
        if positions:
            # Bounding-box diagonal measures actual spatial coverage, unlike
            # accumulated path length, which grows with stationary pose noise.
            result["trajectory_extent_m"] = math.sqrt(sum(
                (max(p[axis] for p in positions) - min(p[axis] for p in positions)) ** 2
                for axis in range(3)))
            result["saved_trajectory_poses"] = len(positions)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("health", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--min-seconds", type=float, default=60.0)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    result = review(args.health)
    content = json.dumps(result, indent=2)
    print(content)
    if args.output:
        args.output.write_text(content + "\n")
    if not args.report_only:
        final = result["final_map"]
        if (result["longest_same_map_tracking_s"] < args.min_seconds or
                not final["imu_ba2"] or final["state"] != 2 or
                final["keyframes"] < 5 or result.get("trajectory_extent_m", 0) < 0.5):
            raise SystemExit("Long mapping check failed: need sustained tracking, inertial refinement, and spatial coverage")
