#!/usr/bin/env python3
"""Replay exact recorded stereo pairs and original IMUs by sensor time.

SQLite is opened read-only. Raw CDR messages are republished unchanged; delivery
timestamps in a bag are not used as camera motion/timing. The native wrapper
still applies rectification and Camera.timeshift once. Each run has a fresh atlas.
"""
import argparse
import csv
import datetime
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import sqlite3
import struct
import subprocess
import sys
import tempfile
import time
from zoneinfo import ZoneInfo

import cv2
import rclpy
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rclpy.signals import SignalHandlerOptions
from rclpy.serialization import deserialize_message
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import Image, Imu
from std_msgs.msg import Header
import yaml

from review_tracking_health import review

LEFT = "/decxin/left/image_raw"
RIGHT = "/decxin/right/image_raw"
IMU = "/decxin/imu"


def positive(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("must be finite and positive")
    return number


def resolve_bag_path(path, dataset_dir=None):
    workspace = Path(os.environ.get("ROS_WS", "/home/gkk/ros2_ws"))
    dataset_dir = Path(dataset_dir or os.environ.get("DECXIN_DATASET_DIR", workspace / "datasets_decxin")).expanduser().resolve()
    if path is None:
        completed = []
        for metadata in dataset_dir.glob("*/metadata.yaml"):
            candidate = metadata.parent
            if candidate.name.startswith(".") or (candidate / ".recording_incomplete").exists():
                continue
            try:
                info = yaml.safe_load(metadata.read_text())["rosbag2_bagfile_information"]
                files = info["relative_file_paths"]
                if (info["storage_identifier"] == "sqlite3" and info["message_count"] > 0
                        and isinstance(files, list) and files
                        and all((candidate / filename).is_file() for filename in files)):
                    completed.append((metadata.stat().st_mtime_ns, candidate.name, candidate))
            except (OSError, ValueError, TypeError, KeyError, yaml.YAMLError):
                continue
        if not completed:
            raise ValueError(f"No completed SQLite bags found in {dataset_dir}. "
                             "Finish recording first, or supply an explicit bag path.")
        return max(completed)[2].resolve()
    path = path.expanduser()
    candidates = [path.resolve()]
    if not path.is_absolute() and len(path.parts) == 1:
        candidates.insert(0, dataset_dir / path)
        home_path = (Path.home() / path).resolve()
        if home_path not in candidates:
            candidates.append(home_path)
    for candidate in candidates:
        if candidate.exists():
            if not candidate.is_dir():
                raise ValueError(f"Bag path is not a directory: {candidate}")
            return candidate
    checked = ", ".join(str(candidate) for candidate in candidates)
    raise ValueError(f"Bag directory not found. Checked: {checked}. Provide an absolute bag path.")


class Bag:
    def __init__(self, path, settings):
        metadata = yaml.safe_load((path / "metadata.yaml").read_text())["rosbag2_bagfile_information"]
        if metadata["storage_identifier"] != "sqlite3":
            raise ValueError("This replay tool expects a ROS 2 SQLite3 bag")
        storage = cv2.FileStorage(str(settings), cv2.FILE_STORAGE_READ)
        try:
            if not storage.isOpened():
                raise ValueError("Cannot open stereo calibration")
            self.shift_ns = round(storage.getNode("Camera.timeshift").real() * 1e9)
            self.size = (int(storage.getNode("Camera.width").real()),
                         int(storage.getNode("Camera.height").real()))
        finally:
            storage.release()
        self.connections = []
        streams = {LEFT: {}, RIGHT: {}, IMU: {}}
        expected_types = {LEFT: "sensor_msgs/msg/Image", RIGHT: "sensor_msgs/msg/Image", IMU: "sensor_msgs/msg/Imu"}
        for filename in metadata["relative_file_paths"]:
            file = (path / filename).resolve()
            db = sqlite3.connect(file.as_uri() + "?mode=ro", uri=True)
            self.connections.append(db)
            number = len(self.connections) - 1
            topics = {tid: name for tid, name, msgtype in db.execute("SELECT id,name,type FROM topics")
                      if name in streams and msgtype == expected_types[name]}
            for tid, message_id, prefix in db.execute("SELECT topic_id,id,substr(data,1,12) FROM messages ORDER BY id"):
                if tid not in topics:
                    continue
                if len(prefix) != 12 or prefix[:2] not in (b"\x00\x00", b"\x00\x01"):
                    raise ValueError("Unexpected CDR header encoding in sensor message")
                seconds, nanoseconds = struct.unpack_from("<iI" if prefix[1] else ">iI", prefix, 4)
                if nanoseconds >= 1_000_000_000:
                    raise ValueError("Invalid sensor header timestamp")
                stamp = seconds * 1_000_000_000 + nanoseconds
                stream = streams[topics[tid]]
                if stamp in stream:
                    raise ValueError(f"Duplicate sensor timestamp on {topics[tid]}")
                stream[stamp] = (number, message_id)
        if not all(streams.values()):
            raise ValueError("Bag must contain nonempty left/right Image and Imu topics")
        self.imu = sorted(streams[IMU].items())
        common = sorted(streams[LEFT].keys() & streams[RIGHT].keys())
        self.pairs = [(stamp + self.shift_ns, streams[LEFT][stamp], streams[RIGHT][stamp])
                      for stamp in common if self.imu[0][0] < stamp + self.shift_ns < self.imu[-1][0]]
        if not self.pairs:
            raise ValueError("No stereo pairs with preceding/following IMU coverage")
        for topic in (LEFT, RIGHT):
            stamp, reference = min(streams[topic].items())
            image = deserialize_message(self.read(reference), Image)
            actual_stamp = image.header.stamp.sec * 1_000_000_000 + image.header.stamp.nanosec
            if actual_stamp != stamp or (image.width, image.height) != self.size:
                raise ValueError("Image header or dimensions disagree with recorded calibration")
        gaps = [b[0] - a[0] for a, b in zip(self.imu, self.imu[1:])]
        self.report = {"bag": str(path), "counts": {topic: len(stream) for topic, stream in streams.items()},
                       "exact_stereo_pairs": len(common), "pairs_with_imu_coverage": len(self.pairs),
                       "unmatched_image_messages": len(streams[LEFT].keys() ^ streams[RIGHT].keys()),
                       "sensor_span_s": (self.imu[-1][0] - self.imu[0][0]) / 1e9,
                       "imu_max_gap_ms": max(gaps, default=0) / 1e6,
                       "camera_timeshift_s": self.shift_ns / 1e9,
                       "image_size": self.size, "replay_order": "sensor header time; exact stereo pairs together",
                       "payloads_and_header_stamps": "unchanged serialized CDR"}

    def read(self, reference):
        number, message_id = reference
        return self.connections[number].execute("SELECT data FROM messages WHERE id=?", (message_id,)).fetchone()[0]

    def close(self):
        for connection in self.connections:
            connection.close()


def write_settings(source, target):
    text = source.read_text()
    text = re.sub(r"(?m)^System\.(?:LoadAtlasFromFile|SaveAtlasToFile)\s*:.*\n?", "", text)
    target.write_text(text.rstrip() + '\n\nSystem.SaveAtlasToFile: "Map"\n')


def select_tracking_pairs(pairs, max_fps):
    """Apply the live buffer's fixed-phase selection before lockstep delivery."""
    period = 1.0 / max_fps
    tolerance = min(.001, period * .02)
    selected, origin, last, due, tick = [], None, None, None, 0
    for pair in pairs:
        stamp = pair[0] / 1e9
        if last is not None and (stamp + tolerance < due or stamp - last + tolerance < period):
            continue
        if origin is None:
            origin, tick = stamp, 1
        else:
            tick = max(tick + 1, math.floor((stamp + tolerance - origin) / period) + 1)
        due, last = origin + tick * period, stamp
        selected.append(pair)
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bag", type=Path, nargs="?",
                        help="Bag directory; default: newest completed bag in ROS_WS/datasets_decxin. "
                             "Bare names are searched there first, then the current and home directories")
    parser.add_argument("--rate", type=positive, default=0.5, help="Playback speed (default 0.5)")
    parser.add_argument("--max-fps", type=positive, default=15.0, help="Tracking frames per recorded second")
    parser.add_argument("--settings", type=Path, help="Override the bag's saved calibration")
    parser.add_argument("--sensor-mode", choices=("stereo-imu", "stereo"), default="stereo-imu",
                        help="Native ORB-SLAM3 mode; stereo does not subscribe to IMU")
    parser.add_argument("--lockstep", action="store_true",
                        help="Use identical selected image stamps and wait for every frame to finish")
    parser.add_argument("--output", type=Path,
                        help="New directory for map, trajectories and logs (default: a new run in ROS_WS/output_decxin)")
    parser.add_argument("--domain-id", type=int, default=93, help="Isolated ROS domain (default 93)")
    parser.add_argument("--headless", action="store_true", help="Disable viewer and exit after playback")
    parser.add_argument("--exit-after-playback", action="store_true", help="Save and close automatically after playback")
    parser.add_argument("--check", action="store_true", help="Validate bag/calibration without starting SLAM")
    args = parser.parse_args()
    visual_loop_mode = os.environ.get("ORB_SLAM3_VISUAL_LOOP_WITH_IMU") == "1"
    if visual_loop_mode and args.sensor_mode != "stereo-imu":
        parser.error("Visual-loop-with-IMU mode requires --sensor-mode stereo-imu")
    if not 0 <= args.domain_id <= 232:
        parser.error("--domain-id must be between 0 and 232")
    workspace = Path(os.environ.get("ROS_WS", "/home/gkk/ros2_ws"))
    installation = Path(os.environ.get("ROS_INSTALL", str(workspace / "install_decxin")))
    binary = installation / "orbslam3_decxin/lib/orbslam3_decxin/orbslam3_decxin_node"
    if not binary.is_file():
        binary = installation / "lib/orbslam3_decxin/orbslam3_decxin_node"
    vocabulary = Path(os.environ.get("VOCAB", str(Path(os.environ["ORB_SLAM3_ROOT"]) / "Vocabulary/ORBvoc.txt")))
    bag_path = resolve_bag_path(args.bag)
    saved_settings = bag_path / "decxin/decxin_slam.yaml"
    has_saved_settings = saved_settings.is_file() and saved_settings.stat().st_size > 0
    settings = (args.settings or (saved_settings if has_saved_settings else
                                workspace / "src/orbslam3_decxin/config/decxin_slam.yaml")).expanduser().resolve()
    if not binary.is_file() or not vocabulary.is_file() or not settings.is_file() or settings.stat().st_size == 0:
        raise ValueError("Missing native SLAM executable, vocabulary or nonempty stereo calibration")
    print(f"Using bag: {bag_path}\nUsing calibration: {settings}", flush=True)
    print("Indexing recorded sensor timestamps ...", flush=True)
    bag = Bag(bag_path, settings)
    try:
        print(json.dumps(bag.report, indent=2), flush=True)
        if args.check:
            with tempfile.TemporaryDirectory(prefix="decxin_replay_check_") as folder:
                proposal = Path(folder) / "replay_settings.yaml"
                write_settings(settings, proposal)
                subprocess.run([str(binary), str(vocabulary), str(proposal), "--check"], check=True)
            print("PASS: bag, exact stereo pairs, IMU coverage and recorded calibration", flush=True)
            return
        stopped = False
        def request_stop(signum, frame):
            nonlocal stopped
            stopped = True
        signal.signal(signal.SIGINT, request_stop)
        signal.signal(signal.SIGTERM, request_stop)
        env = os.environ.copy()
        env.update(ROS_DOMAIN_ID=str(args.domain_id), ROS_LOCALHOST_ONLY="1")
        if not args.headless and not env.get("DISPLAY"):
            if Path("/tmp/.X11-unix/X1").exists():
                env["DISPLAY"] = ":1"
            else:
                raise ValueError("No desktop DISPLAY; run on the monitor's terminal or use --headless")
        # Only this replay uses its own domain; live capture/SLAM is unaffected.
        os.environ.update(ROS_DOMAIN_ID=str(args.domain_id), ROS_LOCALHOST_ONLY="1")
        domain_lock = open(f"/tmp/decxin_replay_domain_{args.domain_id}.lock", "a")
        fcntl.flock(domain_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        stamp = datetime.datetime.now(ZoneInfo("America/Los_Angeles")).strftime("%Y%m%d_%H%M%S")
        output_root = Path(env.get("DECXIN_OUTPUT_DIR", str(workspace / "output_decxin")))
        output = (args.output or output_root / f"{bag_path.name}_slam_{stamp}_{os.getpid()}").expanduser().resolve()
        output.mkdir(parents=True, exist_ok=False)
        replay_settings = output / "replay_settings.yaml"
        write_settings(settings, replay_settings)
        pairs = select_tracking_pairs(bag.pairs, args.max_fps) if args.lockstep else bag.pairs
        pair_digest = hashlib.sha256(b"".join(struct.pack("<q", p[0] - bag.shift_ns) for p in pairs)).hexdigest()
        manifest = {**bag.report, "settings_source": str(settings), "playback_rate": args.rate,
                    "tracking_max_fps": args.max_fps, "ros_domain_id": args.domain_id,
                    "sensor_mode": args.sensor_mode, "lockstep": args.lockstep,
                    "selected_stereo_pairs": len(pairs), "selected_raw_stamp_sha256": pair_digest}
        if visual_loop_mode:
            manifest["loop_policy"] = {
                "mode": "visual_with_imu_tracking",
                "max_yaw_rad": float(env.get("ORB_SLAM3_VISUAL_LOOP_MAX_YAW_RAD", str(math.pi/9))),
                "correction": "gravity_preserving_with_visual_projection_verification",
                "minimum_projected_matches": 80}
        (output / "PlaybackInput.json").write_text(json.dumps(manifest, indent=2) + "\n")
        env.update(ORB_SLAM3_TRAJECTORY_DIR=str(output), ROS_LOG_DIR=str(output / "ros_logs"))
        os.environ["ROS_LOG_DIR"] = env["ROS_LOG_DIR"]
        process = None
        node = None
        try:
            with (output / "runtime.log").open("w") as log:
                process = subprocess.Popen([str(binary), str(vocabulary), str(replay_settings),
                    "--ros-args", "-p", "rectify:=true", "-p", f"max_fps:={args.max_fps}",
                    "-p", f"use_imu:={'true' if args.sensor_mode == 'stereo-imu' else 'false'}",
                    "-p", f"decimate:={'false' if args.lockstep else 'true'}",
                    "-p", f"publish_processing_ack:={'true' if args.lockstep else 'false'}",
                    "-p", f"use_viewer:={'false' if args.headless else 'true'}", "-p", "use_sim_time:=true"],
                    env=env, cwd=output, stdout=log, stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL, start_new_session=True)
                deadline = time.monotonic() + 60
                while True:
                    startup_log = (output / "runtime.log").read_text()
                    gate_ready = not visual_loop_mode or "DECXIN_VISUAL_LOOP_CONFIG " in startup_log
                    if "Ready: orbslam3_decxin" in startup_log and gate_ready:
                        break
                    if stopped:
                        return
                    if process.poll() is not None or time.monotonic() > deadline:
                        raise RuntimeError(f"SLAM or requested loop-policy startup failed; see {output / 'runtime.log'}")
                    time.sleep(0.1)
                rclpy.init(args=[], signal_handler_options=SignalHandlerOptions.NO)
                node = rclpy.create_node("decxin_recorded_sensor_player")
                publishers = {LEFT: node.create_publisher(Image, LEFT, QoSProfile(depth=30, reliability=ReliabilityPolicy.RELIABLE)),
                              RIGHT: node.create_publisher(Image, RIGHT, QoSProfile(depth=30, reliability=ReliabilityPolicy.RELIABLE))}
                if args.sensor_mode == 'stereo-imu':
                    publishers[IMU] = node.create_publisher(Imu, IMU, QoSProfile(depth=2000, reliability=ReliabilityPolicy.RELIABLE))
                processed_stamps = set()
                if args.lockstep:
                    acknowledgement = node.create_subscription(Header, "/orbslam3/processed_frame",
                        lambda msg: processed_stamps.add(msg.stamp.sec * 1_000_000_000 + msg.stamp.nanosec), 10)
                clock_pub = node.create_publisher(Clock, "/clock", 10)
                deadline = time.monotonic() + 30
                while (not all(publisher.get_subscription_count() for publisher in publishers.values()) or
                       (args.lockstep and not node.count_publishers("/orbslam3/processed_frame"))):
                    if stopped:
                        return
                    if process.poll() is not None or time.monotonic() > deadline:
                        raise RuntimeError("SLAM subscriptions did not connect to replay publishers")
                    rclpy.spin_once(node, timeout_sec=0.05)
                print(f"Playback started at {args.rate}x; map viewer {'disabled' if args.headless else 'enabled'}.\nResults: {output}", flush=True)
                origin = bag.imu[0][0]
                started = time.monotonic()
                next_report = started
                imu_index = 0
                delivered_pairs = 0
                delivered_imu = 0
                last_clock_stamp = origin
                def emit(stamp_ns, topic, reference):
                    nonlocal next_report, last_clock_stamp
                    target = started + (stamp_ns - origin) / 1e9 / args.rate
                    while time.monotonic() < target:
                        if stopped or process.poll() is not None:
                            return False
                        time.sleep(max(0, min(0.01, target - time.monotonic())))
                    if stopped or process.poll() is not None:
                        return False
                    clock = Clock()
                    last_clock_stamp = max(last_clock_stamp, stamp_ns)
                    clock.clock.sec, clock.clock.nanosec = divmod(last_clock_stamp, 1_000_000_000)
                    clock_pub.publish(clock)
                    publishers[topic].publish(bag.read(reference))
                    rclpy.spin_once(node, timeout_sec=0)
                    if time.monotonic() >= next_report:
                        print(f"Replay {(stamp_ns-origin)/1e9:.1f}/{bag.report['sensor_span_s']:.1f}s; stereo pairs sent={delivered_pairs}", flush=True)
                        next_report = time.monotonic() + 10
                    return True
                for image_stamp, left, right in pairs:
                    while imu_index < len(bag.imu) and bag.imu[imu_index][0] <= image_stamp:
                        if IMU in publishers and not emit(bag.imu[imu_index][0], IMU, bag.imu[imu_index][1]):
                            break
                        delivered_imu += IMU in publishers
                        imu_index += 1
                    # A selected image needs the first IMU endpoint at/after it.
                    # In lockstep we cannot wait for the next image to supply it.
                    if args.lockstep and IMU in publishers and imu_index < len(bag.imu):
                        if not emit(bag.imu[imu_index][0], IMU, bag.imu[imu_index][1]):
                            break
                        imu_index += 1
                        delivered_imu += 1
                    if stopped or process.poll() is not None:
                        break
                    if not emit(image_stamp, LEFT, left):
                        break
                    # Publish the paired right eye immediately, with identical
                    # original header stamp; never substitute another frame.
                    publishers[RIGHT].publish(bag.read(right))
                    delivered_pairs += 1
                    if args.lockstep:
                        raw_stamp = image_stamp - bag.shift_ns
                        deadline = time.monotonic() + 60
                        while raw_stamp not in processed_stamps:
                            if stopped or process.poll() is not None:
                                break
                            if time.monotonic() > deadline:
                                raise RuntimeError(f"No processed-frame acknowledgement for {raw_stamp}")
                            rclpy.spin_once(node, timeout_sec=.01)
                        if stopped or process.poll() is not None:
                            break
                while imu_index < len(bag.imu) and not stopped and process.poll() is None:
                    if IMU in publishers and not emit(bag.imu[imu_index][0], IMU, bag.imu[imu_index][1]):
                        break
                    delivered_imu += IMU in publishers
                    imu_index += 1
                if process.poll() is not None:
                    raise RuntimeError(f"SLAM exited during replay; see {output / 'runtime.log'}")
                manifest.update(delivered_stereo_pairs=delivered_pairs, delivered_imu_samples=delivered_imu,
                                processed_frame_acknowledgements=len(processed_stamps),
                                processed_raw_stamp_sha256=hashlib.sha256(b"".join(
                                    struct.pack("<q", t) for t in sorted(processed_stamps))).hexdigest(),
                                playback_complete=not stopped,
                                playback_wall_s=time.monotonic()-started)
                (output / "PlaybackInput.json").write_text(json.dumps(manifest, indent=2) + "\n")
                if not stopped:
                    print("Playback complete. Allowing mapping to finish ...", flush=True)
                    deadline = time.monotonic() + 5
                    while not stopped and time.monotonic() < deadline:
                        time.sleep(0.1)
                    if not args.headless and not args.exit_after_playback:
                        print("Inspect the Map Viewer now. Press Ctrl+C in this terminal to save Map.osa and trajectories and close.", flush=True)
                        while not stopped and process.poll() is None:
                            time.sleep(0.2)
        finally:
            if node:
                node.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()
            if process and process.poll() is None:
                print("Saving map and trajectories ...", flush=True)
                os.killpg(process.pid, signal.SIGINT)
                try:
                    process.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGTERM)
                    process.wait(timeout=10)
                    raise RuntimeError("SLAM did not finish exporting; see runtime.log")
            health = output / "TrackingHealth.csv"
            has_frames = False
            if health.is_file():
                with health.open() as stream:
                    has_frames = next(csv.DictReader(stream), None) is not None
            if has_frames:
                summary = review(health)
                summary["atlas_file"] = str(output / "Map.osa") if (output / "Map.osa").is_file() else None
                summary["slam_exit_status"] = process.returncode if process else None
                (output / "TrackingSummary.json").write_text(json.dumps(summary, indent=2) + "\n")
                print(json.dumps(summary, indent=2), flush=True)
            domain_lock.close()
            if process and process.returncode not in (0, 130):
                raise RuntimeError(f"SLAM shutdown status {process.returncode}; see {output / 'runtime.log'}")
            if has_frames and not (output / "Map.osa").is_file():
                raise RuntimeError(f"SLAM did not save Map.osa; see {output / 'runtime.log'}")
            print(f"Saved replay results: {output}", flush=True)
    finally:
        bag.close()


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as error:
        sys.exit(f"Replay failed: {error}")
