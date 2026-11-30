#!/usr/bin/env python3
"""Run the existing home launcher for a bounded, viewer-enabled live map check."""
import argparse
import os
from pathlib import Path
import signal
import subprocess
import time

WORKSPACE = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=125)
    parser.add_argument("--output", type=Path, default=WORKSPACE / "tests/results/long_mapping")
    parser.add_argument("--report-only", action="store_true",
                        help="Collect launch/tracking health without requiring long-map thresholds")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    log_path = args.output / "runtime.log"
    env = os.environ.copy()
    env.update(ROS_DOMAIN_ID="92", ROS_LOCALHOST_ONLY="1", RMW_IMPLEMENTATION="rmw_fastrtps_cpp",
               USE_VIEWER="true", ORB_SLAM3_TRAJECTORY_DIR=str(args.output.resolve()),
               ROS_LOG_DIR=str((args.output / "ros_logs").resolve()))
    process = None
    try:
        with log_path.open("w") as log:
            process = subprocess.Popen(["bash", str(Path.home() / "start_slam_decxin.sh")],
                                       env=env, stdout=log, stderr=subprocess.STDOUT,
                                       start_new_session=True)
            timeout = time.monotonic() + 60
            while "Ready: orbslam3_decxin" not in log_path.read_text():
                if process.poll() is not None:
                    raise RuntimeError("Launcher exited before tracking; see " + str(log_path))
                if time.monotonic() > timeout:
                    raise RuntimeError("Tracking startup timed out; see " + str(log_path))
                time.sleep(0.2)
            activity = "collecting tracking health" if args.report_only else "move the camera"
            print(f"READY: viewer-enabled mapping started; {activity} for {args.seconds:.0f}s", flush=True)
            end = time.monotonic() + args.seconds
            last_line = None
            while time.monotonic() < end:
                if process.poll() is not None:
                    raise RuntimeError("Mapping exited early; see " + str(log_path))
                lines = [line for line in log_path.read_text().splitlines() if "Tracking state=" in line]
                if lines and lines[-1] != last_line:
                    last_line = lines[-1]
                    print(last_line, flush=True)
                time.sleep(2)
            os.killpg(process.pid, signal.SIGINT)
            status = process.wait(timeout=30)
            if status not in (0, 130):
                raise RuntimeError(f"Launcher shutdown status {status}; see {log_path}")
        print("STOPPED: trajectories and tracking health saved to " + str(args.output), flush=True)
        review = ["python3", str(WORKSPACE / "tools/review_tracking_health.py"),
                  str(args.output / "TrackingHealth.csv"), "--output",
                  str(args.output / "summary.json")]
        if args.report_only:
            review.append("--report-only")
        subprocess.run(review, check=True)
    finally:
        if process and process.poll() is None:
            os.killpg(process.pid, signal.SIGINT)
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGTERM)
                process.wait(timeout=10)
