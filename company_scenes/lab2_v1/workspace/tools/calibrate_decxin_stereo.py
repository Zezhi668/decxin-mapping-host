#!/usr/bin/env python3
"""Collect an exact-pair checkerboard calibration without changing active settings.

Run with the existing DECXIN driver publishing its raw 640x512 cropped images.
For a monitor whose square size is unmeasured, use --square 0: the proposal
preserves the existing stereo baseline instead of claiming a measured scale.
The fullscreen target opens only when --display-board is supplied.
"""
import argparse
from collections import OrderedDict
import json
import math
import os
from pathlib import Path
import tempfile
import threading
import time

os.environ["OPENCV_OPENCL_RUNTIME"] = "disabled"
import cv2
import numpy as np

# This collector only processes CPU arrays. Avoid the board computer's broken
# OpenCL compiler path and its repeated fallback errors during corner finding.
cv2.ocl.setUseOpenCL(False)

WINDOW = "DECXIN stereo calibration target"


def checkerboard_canvas(width, height, columns=8, rows=6, square_pixels=0):
    """Draw 9x7 square pixels on a native-size canvas, with a quiet border."""
    maximum = min((width - 64) // (columns + 1), (height - 64) // (rows + 1))
    side = square_pixels or min(100, maximum)
    if side < 24 or side > maximum:
        raise ValueError("Checkerboard needs square pixels >=24 and a 32-pixel border")
    image = np.full((height, width, 3), 255, np.uint8)
    x0 = (width - (columns + 1) * side) // 2
    y0 = (height - (rows + 1) * side) // 2
    for row in range(rows + 1):
        for column in range(columns + 1):
            if (row + column) % 2 == 0:
                image[y0 + row * side:y0 + (row + 1) * side,
                      x0 + column * side:x0 + (column + 1) * side] = 0
    return image, side


def settings_values(path):
    source = cv2.FileStorage(str(path), cv2.FILE_STORAGE_READ)
    if not source.isOpened():
        raise ValueError("Cannot read existing settings: " + str(path))
    values = {}
    try:
        for key in source.root().keys():
            node = source.getNode(key)
            if node.isString():
                values[key] = node.string()
            elif node.isInt():
                values[key] = int(node.real())
            elif node.isReal():
                values[key] = float(node.real())
            elif node.isMap():
                values[key] = node.mat()
            else:
                raise ValueError("Unsupported settings node: " + key)
    finally:
        source.release()
    if (values.get("Camera.width"), values.get("Camera.height")) != (640, 512):
        raise ValueError("This collector preserves the existing 640x512 crop/resize geometry")
    for key in ("LEFT.R", "Tbc", "Camera.fx", "Camera.bf"):
        if key not in values:
            raise ValueError("Existing settings lack " + key)
    return values


def object_corners(columns, rows, square):
    points = np.zeros((columns * rows, 3), np.float32)
    points[:, :2] = np.mgrid[:columns, :rows].T.reshape(-1, 2) * square
    return points


def find_corners(gray, pattern):
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FAST_CHECK
    found, corners = cv2.findChessboardCorners(gray, pattern, flags)
    if not found and hasattr(cv2, "findChessboardCornersSB"):
        found, corners = cv2.findChessboardCornersSB(gray, pattern, cv2.CALIB_CB_NORMALIZE_IMAGE)
    if not found:
        return None
    corners = cv2.cornerSubPix(gray, np.asarray(corners, np.float32), (5, 5), (-1, -1),
                              (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 40, 0.005))
    corners = corners.reshape(-1, 2)
    # The symmetric board admits a 180-degree numbering ambiguity. Keep its
    # image horizontal direction consistent, then align the right view below.
    if corners[-1, 0] < corners[0, 0]:
        corners = corners[::-1].copy()
    return corners


def pose_descriptor(corners, columns, rows, image_size):
    width, height = image_size
    grid = corners.reshape(rows, columns, 2)
    tl, tr, bl, br = grid[0, 0], grid[0, -1], grid[-1, 0], grid[-1, -1]
    top, bottom = np.linalg.norm(tr - tl), np.linalg.norm(br - bl)
    left, right = np.linalg.norm(bl - tl), np.linalg.norm(br - tr)
    center = corners.mean(axis=0) / (width, height)
    return np.array([*center, (top + bottom) / (2 * width), (left + right) / (2 * height),
                     0.5 * (top - bottom) / max(top + bottom, 1),
                     0.5 * (left - right) / max(left + right, 1),
                     math.atan2(float(tr[1] - tl[1]), float(tr[0] - tl[0])) / math.pi], float)


def board_sharpness(gray, corners):
    low = np.maximum(np.floor(corners.min(axis=0)).astype(int) - 8, 0)
    high = np.minimum(np.ceil(corners.max(axis=0)).astype(int) + 9, gray.shape[::-1])
    crop = gray[low[1]:high[1], low[0]:high[0]]
    return float(cv2.Laplacian(crop, cv2.CV_64F).var())


def sufficient_collection_coverage(observations):
    if not observations["left_corners"]:
        return False
    points = np.concatenate(observations["left_corners"])
    descriptors = np.asarray(observations["descriptors"])
    corner_span = np.ptp(points, axis=0) / (640, 512)
    center_span = np.ptp(descriptors[:, :2], axis=0)
    perspective_span = np.ptp(descriptors[:, 4:6], axis=0)
    return bool(np.all(corner_span > 0.60) and np.all(center_span > 0.18) and
                np.max(perspective_span) > 0.015)


class ExactPairSlot:
    """DDS callbacks retain messages only; detection stays outside callbacks."""
    def __init__(self):
        self.lock = threading.Lock()
        self.left = OrderedDict()
        self.right = OrderedDict()
        self.latest = None
        self.last_pair = -1

    def push(self, side, message):
        stamp = message.header.stamp.sec * 1000000000 + message.header.stamp.nanosec
        with self.lock:
            own, other = (self.left, self.right) if side == "left" else (self.right, self.left)
            own[stamp] = message
            if stamp in other:
                opposite = other.pop(stamp)
                own.pop(stamp)
                if stamp > self.last_pair:
                    self.latest = (stamp, message, opposite) if side == "left" else (stamp, opposite, message)
                    self.last_pair = stamp
            while len(own) > 30:
                own.popitem(last=False)

    def take(self):
        with self.lock:
            latest, self.latest = self.latest, None
            return latest


def save_observations(path, observations, columns, rows, square, source):
    np.savez_compressed(path,
                        left_corners=np.asarray(observations["left_corners"], np.float32),
                        right_corners=np.asarray(observations["right_corners"], np.float32),
                        left_frames=np.asarray(observations["left_frames"], np.uint8),
                        right_frames=np.asarray(observations["right_frames"], np.uint8),
                        timestamps_ns=np.asarray(observations["timestamps_ns"], np.int64),
                        descriptors=np.asarray(observations["descriptors"], float),
                        sharpness=np.asarray(observations["sharpness"], float),
                        pattern=np.asarray([columns, rows], np.int32),
                        square_size_m=np.asarray(square),
                        image_size=np.asarray([640, 512], np.int32),
                        source_settings=np.asarray(str(source)),
                        input_geometry=np.asarray("driver raw 640x512 after existing crop160/resize; mono8"))


def load_observations(path, columns, rows):
    """Read a checkpoint into owned lists while leaving its source untouched."""
    keys = ("left_corners", "right_corners", "left_frames", "right_frames", "timestamps_ns", "descriptors", "sharpness")
    with np.load(path, allow_pickle=False) as archive:
        if tuple(archive["pattern"]) != (columns, rows) or tuple(archive["image_size"]) != (640, 512):
            raise ValueError("Resume NPZ pattern/geometry do not match this collector")
        observations = {key: [value.copy() if isinstance(value, np.ndarray) else value for value in archive[key]] for key in keys}
        square = float(archive["square_size_m"])
    count = len(observations["timestamps_ns"])
    if any(len(observations[key]) != count for key in keys):
        raise ValueError("Resume checkpoint has inconsistent observation counts")
    for side in ("left", "right"):
        if any(c.shape != (columns * rows, 2) for c in observations[side + "_corners"]) or \
                any(frame.shape != (512, 640) for frame in observations[side + "_frames"]):
            raise ValueError("Resume checkpoint has inconsistent corner/frame geometry")
    return observations, square


def collect(args, output, board):
    # Defer ROS dependencies so offline fitting and board generation also work.
    import rclpy
    from rclpy.executors import ExternalShutdownException
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
    from sensor_msgs.msg import Image
    from cv_bridge import CvBridge

    slot = ExactPairSlot()
    rclpy.init(args=[])
    node = Node("decxin_checkerboard_calibration")
    qos = QoSProfile(depth=30, reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST)
    subscriptions = [node.create_subscription(Image, topic, lambda msg, side=side: slot.push(side, msg), qos)
                     for side, topic in (("left", args.left_topic), ("right", args.right_topic))]
    def spin_ros():
        try:
            rclpy.spin(node)
        except ExternalShutdownException:
            pass

    spin = threading.Thread(target=spin_ros, daemon=True)
    spin.start()
    bridge = CvBridge()
    if args.resume:
        observations, args.square = load_observations(args.resume, args.columns, args.rows)
        print(f"RESUMED {len(observations['left_corners'])} poses from {args.resume}; original checkpoint remains unchanged.", flush=True)
    else:
        observations = {key: [] for key in ("left_corners", "right_corners", "left_frames", "right_frames",
                                           "timestamps_ns", "descriptors", "sharpness")}
    next_detection = 0.0
    last_feedback = -math.inf
    started = time.monotonic()

    def show_status(message):
        if args.display_board:
            # Text stays in the screen margins, outside the checkerboard and
            # its quiet border, so fullscreen mode still shows capture progress.
            canvas = board.copy()
            progress = f"DECXIN calibration: accepted {len(observations['left_corners'])}/{args.views} poses"
            cv2.putText(canvas, progress, (25, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (30, 30, 30), 1, cv2.LINE_AA)
            cv2.putText(canvas, message[:125], (25, canvas.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX,
                        0.60, (30, 30, 30), 1, cv2.LINE_AA)
            cv2.imshow(WINDOW, canvas)

    def feedback(message):
        nonlocal last_feedback
        now = time.monotonic()
        if now - last_feedback >= 2:
            print(message, flush=True)
            show_status(message)
            last_feedback = now

    try:
        if args.display_board:
            cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
            cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
            cv2.imshow(WINDOW, board)
            show_status("Aim both cameras at the whole board. Hold each pose still; then move, tilt, or change distance.")
            cv2.waitKey(1)
            print("FULLSCREEN CHECKERBOARD VISIBLE: 9x7 squares, 8x6 internal corners. "
                  "Aim both cameras at the whole board; settle each varied pose briefly.", flush=True)
        print(f"Collecting up to {args.views} stereo poses for {args.duration:.0f}s. "
              "Move the camera across the board, vary distance, and tilt in both axes.", flush=True)
        while rclpy.ok() and time.monotonic() - started < args.duration:
            accepted = len(observations["left_corners"])
            if accepted >= args.views and sufficient_collection_coverage(observations):
                break
            if accepted >= args.views + 10:
                feedback("Additional pose limit reached; complete view coverage remains insufficient.")
                break
            if args.display_board and cv2.waitKey(10) & 0xff in (27, ord("q")):
                break
            now = time.monotonic()
            if now < next_detection:
                time.sleep(0.02)
                continue
            next_detection = now + 1.0
            pair = slot.take()
            if pair is None:
                feedback("Waiting for exact /decxin left/right pairs; keep the existing driver running.")
                continue
            stamp, left_msg, right_msg = pair
            left = np.asarray(bridge.imgmsg_to_cv2(left_msg, desired_encoding="mono8")).copy()
            right = np.asarray(bridge.imgmsg_to_cv2(right_msg, desired_encoding="mono8")).copy()
            if left.shape != (512, 640) or right.shape != (512, 640):
                raise ValueError("Input geometry changed: collector requires unrectified 640x512 images")
            lc, rc = find_corners(left, (args.columns, args.rows)), find_corners(right, (args.columns, args.rows))
            if lc is None or rc is None:
                feedback(f"Accepted {len(observations['left_corners'])}/{args.views}: whole 8x6-corner board must be visible in BOTH eyes.")
                continue
            if np.dot(lc[args.columns - 1] - lc[0], rc[args.columns - 1] - rc[0]) < 0:
                rc = rc[::-1].copy()
            sharpness = [board_sharpness(left, lc), board_sharpness(right, rc)]
            if min(sharpness) < args.min_sharpness:
                feedback(f"Board is blurred (sharpness {min(sharpness):.1f}); hold still and improve focus/light.")
                continue
            near_edge = min(float(lc.min()), float(rc.min())) < 5 or \
                max(lc[:, 0].max(), rc[:, 0].max()) > 634 or max(lc[:, 1].max(), rc[:, 1].max()) > 506
            if near_edge:
                feedback("Leave a small image margin around every board corner.")
                continue
            initial_descriptor = pose_descriptor(lc, args.columns, args.rows, (640, 512))
            small_board = initial_descriptor[2] < 0.28
            if small_board:
                feedback(f"Move closer: board width {initial_descriptor[2] * 100:.0f}% of image; aim for 35-50% while both eyes see all corners.")
            # Compare a REAL subsequent hardware pair, not corners detected
            # twice on the same frame. Keep GUI events responsive while waiting.
            second_pair = None
            settle_deadline = min(started + args.duration, time.monotonic() + max(0.75, args.settle_seconds * 3))
            stopped = False
            while time.monotonic() < settle_deadline and rclpy.ok():
                if args.display_board and cv2.waitKey(10) & 0xff in (27, ord("q")):
                    stopped = True
                    break
                candidate = slot.take()
                if candidate is not None and candidate[0] - stamp >= args.settle_seconds * 1000000000:
                    second_pair = candidate
                    break
                time.sleep(0.005)
            if stopped:
                break
            if second_pair is None:
                feedback("Waiting for a new stereo pair to check that the camera has settled.")
                continue
            second_stamp, second_left_msg, second_right_msg = second_pair
            second_left = np.asarray(bridge.imgmsg_to_cv2(second_left_msg, desired_encoding="mono8")).copy()
            second_right = np.asarray(bridge.imgmsg_to_cv2(second_right_msg, desired_encoding="mono8")).copy()
            if second_left.shape != (512, 640) or second_right.shape != (512, 640):
                raise ValueError("Input geometry changed while checking camera settling")
            second_lc = find_corners(second_left, (args.columns, args.rows))
            second_rc = find_corners(second_right, (args.columns, args.rows))
            if second_lc is None or second_rc is None:
                feedback("Keep the whole board visible in both eyes while the camera settles.")
                continue
            if min(float(second_lc.min()), float(second_rc.min())) < 5 or \
                    max(second_lc[:, 0].max(), second_rc[:, 0].max()) > 634 or \
                    max(second_lc[:, 1].max(), second_rc[:, 1].max()) > 506:
                feedback("Leave a small image margin around every board corner.")
                continue
            if np.dot(second_lc[args.columns - 1] - second_lc[0], second_rc[args.columns - 1] - second_rc[0]) < 0:
                second_rc = second_rc[::-1].copy()
            second_sharpness = [board_sharpness(second_left, second_lc), board_sharpness(second_right, second_rc)]
            motion = max(np.sqrt(np.mean(np.sum((lc - second_lc) ** 2, axis=1))),
                         np.sqrt(np.mean(np.sum((rc - second_rc) ** 2, axis=1))))
            if motion > args.max_motion or min(second_sharpness) < args.min_sharpness:
                if small_board:
                    feedback(f"Move closer first (board width {initial_descriptor[2] * 100:.0f}%, desired 35-50%); then briefly settle the camera.")
                else:
                    feedback(f"Briefly hold still: corner motion {motion:.1f}px over {(second_stamp - stamp) / 1e6:.0f}ms (limit {args.max_motion:.0f}px).")
                continue
            # Save SECOND-frame corners with their corresponding SECOND raw
            # images and timestamp; never mix a settled observation with frame1.
            settle_ms = (second_stamp - stamp) / 1e6
            stamp, left, right, lc, rc, sharpness = second_stamp, second_left, second_right, second_lc, second_rc, second_sharpness
            descriptor = pose_descriptor(lc, args.columns, args.rows, (640, 512))
            if observations["descriptors"] and min(np.linalg.norm(descriptor - prior)
                                                    for prior in observations["descriptors"]) < args.pose_distance:
                feedback("This pose is already represented; shift the camera, change distance, or tilt it.")
                continue
            for key, value in (("left_corners", lc), ("right_corners", rc), ("left_frames", left),
                               ("right_frames", right), ("timestamps_ns", stamp),
                               ("descriptors", descriptor), ("sharpness", sharpness)):
                observations[key].append(value)
            save_observations(output / "observations.npz", observations, args.columns, args.rows, args.square, args.settings)
            print(f"ACCEPTED {len(observations['left_corners'])}/{args.views}: "
                  f"center=({descriptor[0]:.2f},{descriptor[1]:.2f}), "
                  f"size=({descriptor[2]:.2f},{descriptor[3]:.2f}), sharpness={min(sharpness):.0f}, "
                  f"settle={settle_ms:.0f}ms, motion={motion:.1f}px", flush=True)
            show_status(f"Pose accepted. Move closer: board width {descriptor[2] * 100:.0f}%, desired 35-50%." if descriptor[2] < 0.28 else
                        "Pose accepted. Move to another part of the image, change distance, or tilt in both axes.")
            if len(observations["left_corners"]) >= args.views and not sufficient_collection_coverage(observations):
                print("More coverage needed: reach image edges and vary perspective tilt; collecting extra views.", flush=True)
    finally:
        save_observations(output / "observations.npz", observations, args.columns, args.rows, args.square, args.settings)
        if args.display_board:
            cv2.destroyWindow(WINDOW)
            cv2.waitKey(1)
        if rclpy.ok():
            rclpy.shutdown()
        spin.join(timeout=5)
        node.destroy_node()
        del subscriptions
    return observations


def fit_camera(objects, images, image_size, fix_k3=True):
    fit = cv2.calibrateCameraExtended(objects, images, image_size, None, None,
                                     flags=cv2.CALIB_FIX_K3 if fix_k3 else 0,
                                     criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-7))
    rms, k, d, rotations, translations, uncertainty, _, per_view = fit
    return {"rms": float(rms), "K": k, "D": d.reshape(1, -1), "rotations": rotations,
            "translations": translations, "uncertainty": uncertainty.ravel(), "per_view": per_view.ravel()}


def fit_stereo(objects, left, right, image_size, joint_intrinsics=False, fix_k3=True):
    lcam, rcam = fit_camera(objects, left, image_size, fix_k3), fit_camera(objects, right, image_size, fix_k3)
    flags = cv2.CALIB_USE_INTRINSIC_GUESS if joint_intrinsics else cv2.CALIB_FIX_INTRINSIC
    if fix_k3:
        flags |= cv2.CALIB_FIX_K3
    fit = cv2.stereoCalibrate(objects, left, right, lcam["K"].copy(), lcam["D"].copy(),
                              rcam["K"].copy(), rcam["D"].copy(), image_size,
                              flags=flags,
                              criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-7))
    rms, kl, dl, kr, dr, rotation, translation, essential, fundamental = fit
    if joint_intrinsics:
        for camera, k, d, images in ((lcam, kl, dl, left), (rcam, kr, dr, right)):
            camera["K"], camera["D"] = k, d.reshape(1, -1)
            rotations, translations, errors = [], [], []
            for obj, image in zip(objects, images):
                ok, rv, tv = cv2.solvePnP(obj, image, k, d)
                if not ok:
                    raise ValueError("Joint camera fit could not recover a board pose")
                projected = cv2.projectPoints(obj, rv, tv, k, d)[0].reshape(-1, 2)
                errors.append(float(np.sqrt(np.mean(np.sum((projected - image.reshape(-1, 2)) ** 2, axis=1)))))
                rotations.append(rv)
                translations.append(tv)
            camera["rotations"], camera["translations"] = rotations, translations
            camera["per_view"] = np.asarray(errors)
            camera["rms"] = float(np.sqrt(np.mean(np.square(errors))))
    return {"left": lcam, "right": rcam, "rms": float(rms), "R": rotation, "T": translation,
            "E": essential, "F": fundamental}


def rectification(fit, image_size, translation=None):
    return cv2.stereoRectify(fit["left"]["K"], fit["left"]["D"], fit["right"]["K"], fit["right"]["D"],
                             image_size, fit["R"], fit["T"] if translation is None else translation,
                             flags=cv2.CALIB_ZERO_DISPARITY, alpha=0, newImageSize=image_size)


def row_errors(fit, left, right, image_size):
    rl, rr, pl, pr, *_ = rectification(fit, image_size)
    errors = []
    for lc, rc in zip(left, right):
        lu = cv2.undistortPoints(lc.reshape(-1, 1, 2), fit["left"]["K"], fit["left"]["D"], R=rl, P=pl)
        ru = cv2.undistortPoints(rc.reshape(-1, 1, 2), fit["right"]["K"], fit["right"]["D"], R=rr, P=pr)
        errors.extend(np.abs(lu[:, 0, 1] - ru[:, 0, 1]).tolist())
    return {"median_px": float(np.median(errors)), "p90_px": float(np.percentile(errors, 90)),
            "rms_px": float(np.sqrt(np.mean(np.square(errors)))), "maximum_px": float(np.max(errors))}


def heldout_reprojection(camera, object_points, images):
    errors = []
    for corners in images:
        ok, rotation, translation = cv2.solvePnP(object_points, corners, camera["K"], camera["D"])
        if not ok:
            return [math.inf]
        projected, _ = cv2.projectPoints(object_points, rotation, translation, camera["K"], camera["D"])
        errors.append(float(np.sqrt(np.mean(np.sum((projected.reshape(-1, 2) - corners) ** 2, axis=1)))))
    return errors


def heldout_joint_stereo_reprojection(fit, object_points, left, right):
    """Pose comes from LEFT only; the rigid stereo transform predicts RIGHT."""
    errors = []
    for lc, rc in zip(left, right):
        ok, rotation, translation = cv2.solvePnP(object_points, lc, fit["left"]["K"], fit["left"]["D"])
        if not ok:
            return [math.inf]
        right_rotation = fit["R"] @ cv2.Rodrigues(rotation)[0]
        right_translation = fit["R"] @ translation + fit["T"]
        projected, _ = cv2.projectPoints(object_points, cv2.Rodrigues(right_rotation)[0], right_translation,
                                         fit["right"]["K"], fit["right"]["D"])
        errors.append(float(np.sqrt(np.mean(np.sum((projected.reshape(-1, 2) - rc) ** 2, axis=1)))))
    return errors


def estimate_cell_aspect(training_fit, left, right, columns, rows):
    """Infer rectangular target cells using TRAINING views' orthogonality.

    Orthogonal grid axes remain orthogonal when cells are rectangular. The
    homography constraint h1.T B h2=0 identifies the image of the absolute
    conic B without imposing equal axis lengths. Their metric norm ratio is
    then the physical target's Y/X cell aspect. This uses no EDID dimensions.
    """
    plane = np.mgrid[:columns, :rows].T.reshape(-1, 2).astype(float)
    estimates, report = [], {}
    rng = np.random.default_rng(3103)

    def recover(rows, homographies):
        _, singular, vt = np.linalg.svd(rows)
        if singular[-2] < singular[0] * 0.015:
            raise ValueError("Training poses do not identify the target cell aspect")
        b = vt[-1]
        metric = np.array([[b[0], b[1], b[3]], [b[1], b[2], b[4]], [b[3], b[4], b[5]]])
        metric *= np.sign(np.trace(metric))
        if np.min(np.linalg.eigvalsh(metric)) <= 0:
            raise ValueError("Target aspect metric is not positive definite")
        ratios = np.asarray([math.sqrt(float(h[:, 1] @ metric @ h[:, 1]) /
                                      float(h[:, 0] @ metric @ h[:, 0])) for h in homographies])
        return float(np.median(ratios)), ratios, singular

    for side, views in (("left", left), ("right", right)):
        camera = training_fit[side]
        constraints, homographies = [], []
        for corners in views:
            normalized = cv2.undistortPoints(corners.reshape(-1, 1, 2), camera["K"], camera["D"]).reshape(-1, 2)
            h = cv2.findHomography(plane, normalized, 0)[0]
            if h is None:
                raise ValueError("Could not estimate a training-board homography")
            a, b = h[:, 0], h[:, 1]
            constraint = np.array([a[0] * b[0], a[0] * b[1] + a[1] * b[0], a[1] * b[1],
                                   a[2] * b[0] + a[0] * b[2], a[2] * b[1] + a[1] * b[2], a[2] * b[2]])
            constraints.append(constraint / np.linalg.norm(constraint))
            homographies.append(h)
        constraints, homographies = np.asarray(constraints), np.asarray(homographies)
        aspect, ratios, singular = recover(constraints, homographies)
        bootstrap = []
        for _ in range(80):
            sample = rng.integers(0, len(views), len(views))
            try:
                bootstrap.append(recover(constraints[sample], homographies[sample])[0])
            except ValueError:
                pass
        if len(bootstrap) < 40:
            raise ValueError("Target-aspect estimate is unstable across training poses")
        estimates.append(aspect)
        report[side] = {"physical_cell_y_over_x": aspect, "per_view_aspects": ratios.tolist(),
                        "per_view_iqr": float(np.percentile(ratios, 75) - np.percentile(ratios, 25)),
                        "bootstrap_95percent_interval": np.percentile(bootstrap, [2.5, 97.5]).tolist(),
                        "orthogonality_singular_values": singular.tolist()}
    aspect = float(np.mean(estimates))
    if not 0.90 < aspect < 1.10 or abs(estimates[0] - estimates[1]) > 0.015:
        raise ValueError("Target-aspect estimates are implausible or disagree between cameras")
    report.update({"physical_cell_y_over_x": aspect, "rendered_pixel_cell_y_over_x": 1.0,
                   "method": "training-only homography axis orthogonality; independent of EDID dimensions",
                   "bootstrap_scope": "conditional on the training-only distortion initializer",
                   "heldout_views_used_for_estimation": False})
    return aspect, report


def calibrate(observations, source, columns, rows, square, min_views=30, joint_intrinsics=False, fix_k3=True,
              estimate_target_aspect=False):
    left = [np.asarray(c, np.float32).reshape(-1, 2) for c in observations["left_corners"]]
    right = [np.asarray(c, np.float32).reshape(-1, 2) for c in observations["right_corners"]]
    if len(left) < min_views:
        raise ValueError(f"Only {len(left)} usable poses; need at least {min_views} diverse poses")
    if len(left) != len(right) or any(c.shape != (columns * rows, 2) for c in left + right):
        raise ValueError("Corner observations do not match the requested checkerboard")
    image_size = (640, 512)
    object_points = object_corners(columns, rows, square if square > 0 else 1.0)
    hold_indices = list(range(4, len(left), 5))
    train_indices = [index for index in range(len(left)) if index not in hold_indices]
    train_left, train_right = [left[i] for i in train_indices], [right[i] for i in train_indices]
    target_aspect = 1.0
    aspect_report = None
    if estimate_target_aspect:
        if square != 0:
            raise ValueError("Estimated monitor aspect requires unmeasured square size 0")
        initializer = fit_stereo([object_points] * len(train_indices), train_left, train_right,
                                 image_size, joint_intrinsics, fix_k3)
        target_aspect, aspect_report = estimate_cell_aspect(initializer, train_left, train_right, columns, rows)
        object_points[:, 1] *= target_aspect
    train = fit_stereo([object_points] * len(train_indices), train_left, train_right,
                       image_size, joint_intrinsics, fix_k3)
    hold_l, hold_r = [left[i] for i in hold_indices], [right[i] for i in hold_indices]
    hold_rows = row_errors(train, hold_l, hold_r, image_size)
    hold_left = heldout_reprojection(train["left"], object_points, hold_l)
    hold_right = heldout_reprojection(train["right"], object_points, hold_r)
    hold_joint = heldout_joint_stereo_reprojection(train, object_points, hold_l, hold_r)
    final = fit_stereo([object_points] * len(left), left, right, image_size, joint_intrinsics, fix_k3)
    baseline_prior = float(source["Camera.bf"] / source["Camera.fx"])
    baseline_fitted = float(np.linalg.norm(final["T"]))
    if not math.isfinite(baseline_fitted) or baseline_fitted <= 1e-8:
        raise ValueError("Stereo baseline is degenerate")
    scale = baseline_prior / baseline_fitted if square == 0 else 1.0
    translation = final["T"] * scale
    rl, rr, pl, pr, q, roi_l, roi_r = rectification(final, image_size, translation)
    raw_to_imu = np.asarray(source["Tbc"], float).copy()
    old_rectification = np.eye(4)
    old_rectification[:3, :3] = np.asarray(source["LEFT.R"], float)
    new_raw_from_rectified = np.eye(4)
    new_raw_from_rectified[:3, :3] = rl.T
    new_tbc = raw_to_imu @ old_rectification @ new_raw_from_rectified

    all_corners = np.concatenate(left)
    coverage = (all_corners.max(axis=0) - all_corners.min(axis=0)) / image_size
    centers = np.asarray([c.mean(axis=0) for c in left]) / image_size
    center_span = np.ptp(centers, axis=0)
    normals = np.asarray([cv2.Rodrigues(rv)[0][:, 2] for rv in final["left"]["rotations"]])
    tilt_span = math.degrees(math.acos(float(np.clip(np.min(np.abs(normals @ normals.T)), -1, 1))))
    rotation_deg = float(np.linalg.norm(cv2.Rodrigues(final["R"])[0]) * 180 / math.pi)
    checks = {
        "heldout_row_median_below_1px": hold_rows["median_px"] < 1.0,
        "heldout_row_p90_below_2px": hold_rows["p90_px"] < 2.0,
        "heldout_reprojection_below_1_5px": max(hold_left + hold_right) < 1.5,
        "heldout_joint_stereo_reprojection_below_2px": max(hold_joint) < 2.0,
        "stereo_reprojection_below_1px": final["rms"] < 1.0,
        "camera_per_view_reprojection_below_1_5px": max(np.max(final[s]["per_view"]) for s in ("left", "right")) < 1.5,
        "corner_coverage_above_60percent": bool(np.all(coverage > 0.60)),
        "center_spread_above_18percent": bool(np.all(center_span > 0.18)),
        "board_tilt_span_above_15deg": tilt_span > 15,
        "baseline_between_40_and_90mm": 0.040 < np.linalg.norm(translation) < 0.090,
        "camera_rotation_below_15deg": rotation_deg < 15,
        "baseline_points_to_right_camera": float(translation[0, 0]) < -0.65 * np.linalg.norm(translation),
        "horizontal_rectification": abs(float(pr[1, 3])) < 1e-8 and float(pr[0, 3]) < 0,
    }
    for side in ("left", "right"):
        camera = final[side]
        k, d = camera["K"], camera["D"].ravel()
        checks[side + "_intrinsics_physical"] = bool(np.all(np.isfinite(k)) and np.all(np.isfinite(d)) and
            160 < k[0, 0] < 1280 and 128 < k[1, 1] < 1280 and 0.8 < k[0, 0] / k[1, 1] < 1.2 and
            32 < k[0, 2] < 608 and 25.6 < k[1, 2] < 486.4 and np.max(np.abs(d[[0, 1, 4]])) < 2 and
            np.max(np.abs(d[[2, 3]])) < 0.1)
        checks[side + "_focal_uncertainty_below_8percent"] = bool(
            camera["uncertainty"][0] < 0.08 * k[0, 0] and camera["uncertainty"][1] < 0.08 * k[1, 1])
        checks[side + "_holdout_focal_stability_below_10percent"] = bool(
            np.max(np.abs(np.diag(k)[:2] / np.diag(train[side]["K"])[:2] - 1)) < 0.10)

    proposal = dict(source)
    for side, camera, r, p in (("LEFT", final["left"], rl, pl), ("RIGHT", final["right"], rr, pr)):
        proposal.update({side + ".width": 640, side + ".height": 512, side + ".K": camera["K"],
                         side + ".D": camera["D"], side + ".R": r, side + ".P": p})
    proposal.update({"Camera.fx": float(pl[0, 0]), "Camera.fy": float(pl[1, 1]),
                     "Camera.cx": float(pl[0, 2]), "Camera.cy": float(pl[1, 2]),
                     "Camera.bf": float(-pr[0, 3]), "Camera.k1": 0.0, "Camera.k2": 0.0,
                     "Camera.p1": 0.0, "Camera.p2": 0.0, "Tbc": new_tbc.astype(np.float32),
                     "IMU.Frequency": 304})
    report = {"passed": all(checks.values()), "checks": {key: bool(value) for key, value in checks.items()},
              "accepted_views": len(left), "training_indices": train_indices, "heldout_indices": hold_indices,
              "pattern_internal_corners": [columns, rows], "square_size_m": square,
              "scale_source": "measured checkerboard square" if square > 0 else "assumed existing baseline; monitor square unmeasured",
              "object_unit_to_metre": scale, "baseline_prior_m": baseline_prior,
              "baseline_fitted_object_units": baseline_fitted, "baseline_proposed_m": float(np.linalg.norm(translation)),
              "rotation_degrees": rotation_deg, "corner_coverage_fraction": coverage.tolist(),
              "center_span_fraction": center_span.tolist(), "board_tilt_span_degrees": tilt_span,
              "heldout_row_residual": hold_rows, "heldout_left_reprojection_px": hold_left,
              "heldout_right_reprojection_px": hold_right, "stereo_rms_px": final["rms"],
              "heldout_joint_stereo_reprojection_px": hold_joint,
              "final_row_residual": row_errors(final, left, right, image_size),
              "stereo_R": final["R"].tolist(), "stereo_T_m": translation.tolist(),
              "left_camera_rms_px": final["left"]["rms"], "right_camera_rms_px": final["right"]["rms"],
              "left_per_view_rms_px": final["left"]["per_view"].tolist(),
              "right_per_view_rms_px": final["right"]["per_view"].tolist(),
              "left_intrinsic_uncertainty": final["left"]["uncertainty"].tolist(),
              "right_intrinsic_uncertainty": final["right"]["uncertainty"].tolist(),
              "raw_to_imu_reused": (raw_to_imu @ old_rectification).tolist(), "new_rectified_Tbc": new_tbc.tolist(),
              "retained_camera_timeshift_s": float(source.get("Camera.timeshift", 0)),
              "imu_frequency_hz": 304, "rectification_alpha": 0,
              "left_valid_roi": list(roi_l), "right_valid_roi": list(roi_r),
              "camera_model": "pinhole/radtan; " + ("k3 fixed zero; " if fix_k3 else "k3 fitted; ") +
                              ("stereo jointly refines independent initializers" if joint_intrinsics else "independent cameras; stereo FIX_INTRINSIC"),
              "intrinsic_uncertainty_source": "independent camera initializer" if joint_intrinsics else "independent final camera fit",
              "physical_target_cell_y_over_x": target_aspect,
              "target_aspect_estimation": aspect_report,
              "geometry": "unchanged driver crop160 and resize to 640x512",
              "active_settings_changed": False}
    return proposal, report


def write_settings(path, proposal):
    # OpenCV's Python writer rejects dotted keys although its YAML reader (and
    # ORB-SLAM3) requires Camera.fx etc. Emit its documented matrix format.
    lines = ["%YAML:1.0", "---", "# PROPOSAL ONLY: review proposal.json; active settings were not changed."]
    for key, value in proposal.items():
        if isinstance(value, np.ndarray):
            matrix = np.asarray(value)
            if matrix.ndim != 2 or not np.all(np.isfinite(matrix)):
                raise ValueError("Invalid proposed matrix: " + key)
            dtype = "f" if matrix.dtype == np.float32 else "d"
            data = ", ".join(format(float(number), ".17g") for number in matrix.flat)
            lines.extend([key + ": !!opencv-matrix", f"   rows: {matrix.shape[0]}",
                          f"   cols: {matrix.shape[1]}", "   dt: " + dtype, "   data: [" + data + "]"])
        elif isinstance(value, str):
            lines.append(key + ": " + json.dumps(value))
        elif isinstance(value, (int, float)) and math.isfinite(value):
            lines.append(key + ": " + repr(value))
        else:
            raise ValueError("Invalid proposed scalar: " + key)
    path.write_text("\n".join(lines) + "\n")


def redetect_sb(observations, columns, rows):
    """Redetect saved raw frames with SB's own subpixel estimator, once."""
    cv2.setNumThreads(1)
    result = dict(observations)
    changes = {}
    for side in ("left", "right"):
        updated, differences = [], []
        for index, (image, original) in enumerate(zip(observations[side + "_frames"], observations[side + "_corners"])):
            found, corners = cv2.findChessboardCornersSB(image, (columns, rows),
                         cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_ACCURACY)
            if not found:
                raise ValueError(f"SB accuracy could not redetect {side} view {index}")
            corners = corners.reshape(-1, 2)
            if np.sum((corners[::-1] - original) ** 2) < np.sum((corners - original) ** 2):
                corners = corners[::-1].copy()
            updated.append(corners)
            delta = np.linalg.norm(corners - original, axis=1)
            differences.append({"view": index, "median_px": float(np.median(delta)),
                                "p90_px": float(np.percentile(delta, 90)), "max_px": float(np.max(delta))})
        result[side + "_corners"] = np.asarray(updated, np.float32)
        changes[side] = differences
    result["descriptors"] = np.asarray([pose_descriptor(c, columns, rows, (640, 512)) for c in result["left_corners"]])
    return result, changes


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--settings", type=Path, default=Path(__file__).resolve().parents[1] / "src/orbslam3_decxin/config/decxin_slam.yaml")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--observations", type=Path, help="Fit previously captured NPZ without ROS or a display")
    parser.add_argument("--resume", "--resume-npz", dest="resume", type=Path, help="Retain prior accepted poses and collect additional views into a NEW output directory")
    parser.add_argument("--redetect-sb", action="store_true", help="Redetect saved raw observations with CPU SB accuracy; preserve original NPZ")
    parser.add_argument("--joint-stereo", action="store_true", help="Jointly refine both camera intrinsics from independent initializers")
    parser.add_argument("--free-k3", action="store_true", help="Fit the fifth radial distortion coefficient; hold-out checks still apply")
    parser.add_argument("--estimate-target-aspect", action="store_true", help="Estimate physical monitor cell Y/X aspect from TRAINING views only; requires --square 0")
    parser.add_argument("--columns", type=int, default=8)
    parser.add_argument("--rows", type=int, default=6)
    parser.add_argument("--square", type=float, default=0.0, help="Measured square size in metres (printed target commonly 0.026); default 0 preserves existing baseline scale")
    parser.add_argument("--views", type=int, default=35)
    parser.add_argument("--min-views", type=int, default=30)
    parser.add_argument("--duration", type=float, default=180)
    parser.add_argument("--display-board", action="store_true", help="Explicitly open the fullscreen calibration target")
    parser.add_argument("--board-only", action="store_true", help="Generate the target PNG; optionally show it, without ROS")
    parser.add_argument("--screen-width", type=int, default=1280)
    parser.add_argument("--screen-height", type=int, default=720)
    parser.add_argument("--board-square-pixels", type=int, default=0)
    parser.add_argument("--left-topic", default="/decxin/left/image_raw")
    parser.add_argument("--right-topic", default="/decxin/right/image_raw")
    parser.add_argument("--min-sharpness", type=float, default=40)
    parser.add_argument("--max-motion", type=float, default=3, help="Maximum corner displacement in pixels between settled observations")
    parser.add_argument("--settle-seconds", type=float, default=0.10, help="Compare distinct hardware pairs separated by at least this interval")
    parser.add_argument("--pose-distance", type=float, default=0.035)
    args = parser.parse_args()
    if args.square < 0 or args.rows < 3 or args.columns < 3 or args.min_views < 20 or args.views < args.min_views or args.duration <= 0 or args.settle_seconds <= 0:
        parser.error("Use nonnegative square size, at least 20 views, and positive duration")
    if args.resume and args.observations:
        parser.error("--resume collects additional poses; --observations only fits existing poses")
    output = args.output_dir or Path(tempfile.mkdtemp(prefix="decxin_checkerboard_"))
    output.mkdir(parents=True, exist_ok=True)
    if args.resume and args.resume.resolve() == (output / "observations.npz").resolve():
        parser.error("Resume must use a new output directory to preserve its original NPZ")
    proposal_path = output / "proposed_decxin_slam.yaml"
    if proposal_path.resolve() == args.settings.resolve():
        parser.error("Proposal destination must differ from active settings")
    board, side = checkerboard_canvas(args.screen_width, args.screen_height, args.columns, args.rows, args.board_square_pixels)
    cv2.imwrite(str(output / "checkerboard.png"), board)
    print(f"Artifacts: {output}; target canvas={args.screen_width}x{args.screen_height}, square={side}px, no resizing", flush=True)
    if args.board_only:
        if args.display_board:
            try:
                cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
                cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
                cv2.imshow(WINDOW, board)
                print("FULLSCREEN CHECKERBOARD VISIBLE", flush=True)
                started = time.monotonic()
                while time.monotonic() - started < args.duration:
                    if cv2.waitKey(50) & 0xff in (27, ord("q")):
                        break
            finally:
                cv2.destroyWindow(WINDOW)
                cv2.waitKey(1)
        return 0
    source = settings_values(args.settings)
    try:
        if args.observations:
            with np.load(args.observations, allow_pickle=False) as archive:
                if tuple(archive["pattern"]) != (args.columns, args.rows) or tuple(archive["image_size"]) != (640, 512):
                    raise ValueError("NPZ pattern/geometry do not match command line")
                args.square = float(archive["square_size_m"])
                observations = {key: archive[key] for key in archive.files}
        else:
            observations = collect(args, output, board)
        redetection = None
        if args.redetect_sb:
            observations, redetection = redetect_sb(observations, args.columns, args.rows)
            save_observations(output / "redetected_observations.npz", observations, args.columns, args.rows, args.square, args.settings)
        proposal, report = calibrate(observations, source, args.columns, args.rows, args.square, args.min_views,
                                     args.joint_stereo, not args.free_k3, args.estimate_target_aspect)
        report["source_settings"] = str(args.settings.resolve())
        report["observations_npz"] = str((args.observations or output / "observations.npz").resolve())
        report["proposal_settings"] = str(proposal_path.resolve())
        report["resumed_observations_npz"] = str(args.resume.resolve()) if args.resume else None
        report["settling_interval_seconds"] = args.settle_seconds
        report["sb_corner_changes"] = redetection
        write_settings(proposal_path, proposal)
        (output / "proposal.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(json.dumps({key: report[key] for key in ("passed", "accepted_views", "scale_source", "baseline_proposed_m",
                                                       "heldout_row_residual", "stereo_rms_px")}, indent=2), flush=True)
        if not report["passed"]:
            print("CALIBRATION REJECTED: " + ", ".join(key for key, value in report["checks"].items() if not value), flush=True)
            return 2
        print("CALIBRATION PROPOSAL PASSED; review artifacts before replacing any active settings.", flush=True)
        return 0
    except (ValueError, cv2.error) as error:
        failure = {"passed": False, "error": str(error), "active_settings_changed": False,
                   "observations_npz": str((args.observations or output / "observations.npz").resolve())}
        (output / "proposal.json").write_text(json.dumps(failure, indent=2) + "\n")
        print("CALIBRATION REJECTED: " + str(error), flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
