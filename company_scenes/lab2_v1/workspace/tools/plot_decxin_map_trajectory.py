#!/usr/bin/env python3
"""Overlay a saved DECXIN point map and trajectory in one rotatable 3D figure.

Usage:
  python3 tools/plot_decxin_map_trajectory.py /path/to/slam_result
  python3 tools/plot_decxin_map_trajectory.py /path/to/slam_result --no-show

Reads Map_color.pcd (or Map.pcd), CameraTrajectory.txt, and
KeyFrameTrajectory.txt. Saves map_trajectory.png in the result directory.
Only NumPy and Matplotlib are required; no ROS setup or bag replay is needed.
"""
import argparse
import os
from pathlib import Path
import tempfile
import textwrap

import numpy as np


DEFAULT_RUN = (Path(__file__).resolve().parents[1] / "output_decxin" /
               "decxin_bag_20261015_075402_593_cut_0s_140s_slam_"
               "20261019_070108_163693_stereo_only_140s")


def read_pcd(path):
    """Read scalar-field ASCII/binary PCD, including PCL's packed float RGB."""
    with Path(path).open("rb") as stream:
        header = {}
        while True:
            line = stream.readline()
            if not line:
                raise ValueError("PCD has no DATA header")
            words = line.decode("ascii").strip().split()
            if not words or words[0].startswith("#"):
                continue
            header[words[0].upper()] = words[1:]
            if words[0].upper() == "DATA":
                break
        fields = header["FIELDS"]
        sizes = list(map(int, header["SIZE"]))
        types = header["TYPE"]
        counts = list(map(int, header.get("COUNT", ["1"] * len(fields))))
        if not (len(fields) == len(sizes) == len(types) == len(counts)) or any(c != 1 for c in counts):
            raise ValueError("Expected scalar PCD fields with matching SIZE/TYPE/COUNT")
        if not {"x", "y", "z"} <= set(fields):
            raise ValueError("PCD must contain x, y, z")
        kinds = {"F": "f", "I": "i", "U": "u"}
        dtype = np.dtype([(field, f"<{kinds[kind]}{size}")
                          for field, size, kind in zip(fields, sizes, types)])
        count = int(header["POINTS"][0])
        encoding = header["DATA"][0].lower()
        if encoding == "binary":
            payload = stream.read()
            if len(payload) != count * dtype.itemsize:
                raise ValueError("PCD binary payload size disagrees with POINTS")
            rows = np.frombuffer(payload, dtype=dtype, count=count)
        elif encoding == "ascii":
            rows = np.loadtxt(stream, dtype=dtype, ndmin=1)
            if len(rows) != count:
                raise ValueError("PCD ASCII row count disagrees with POINTS")
        else:
            raise ValueError("Use an uncompressed binary/ASCII PCD export")
    xyz = np.column_stack([rows[field] for field in ("x", "y", "z")]).astype(float)
    rgb = None
    colour = next((field for field in ("rgb", "rgba") if field in fields), None)
    if colour:
        values = np.ascontiguousarray(rows[colour])
        if values.dtype.itemsize != 4:
            raise ValueError("Packed RGB/RGBA must be a 32-bit PCD field")
        packed = values.view("<u4") if values.dtype.kind == "f" else values.astype("<u4")
        rgb = np.column_stack([(packed >> shift) & 255 for shift in (16, 8, 0)]) / 255.0
    finite = np.isfinite(xyz).all(axis=1)
    if not finite.any():
        raise ValueError("PCD contains no finite points")
    return xyz[finite], rgb[finite] if rgb is not None else None


def read_trajectory(path):
    poses = np.loadtxt(path, ndmin=2)
    if poses.shape[1] != 8 or not len(poses) or not np.isfinite(poses).all():
        raise ValueError(f"Expected finite TUM rows: timestamp tx ty tz qx qy qz qw ({path})")
    return poses[np.argsort(poses[:, 0], kind="stable")]


def rotation(quaternion):
    norm = np.linalg.norm(quaternion)
    if norm < 1e-12:
        raise ValueError("Invalid zero quaternion in trajectory")
    x, y, z, w = quaternion / norm
    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)],
        [2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)],
    ])


def camera_in_map_frame(camera, keyframes):
    """Undo native TUM camera origin normalization using shared keyframe poses.

    Native keyframe TUM and PCD already use the same map frame. This is an exact
    pose-coordinate conversion, with no fitted scale or trajectory deformation.
    """
    right = np.clip(np.searchsorted(camera[:, 0], keyframes[:, 0]), 0, len(camera)-1)
    left = np.maximum(right-1, 0)
    indices = np.where(abs(camera[left, 0]-keyframes[:, 0]) <
                       abs(camera[right, 0]-keyframes[:, 0]), left, right)
    common = abs(camera[indices, 0]-keyframes[:, 0]) <= 2e-6
    if not common.any():
        raise ValueError("Camera/keyframe trajectories share no timestamps; use --keyframes")
    anchor = np.flatnonzero(common)[0]
    frame = camera[indices[anchor]]
    keyframe = keyframes[anchor]
    transform_rotation = rotation(keyframe[4:8]) @ rotation(frame[4:8]).T
    transform_translation = keyframe[1:4] - transform_rotation @ frame[1:4]
    xyz = camera[:, 1:4] @ transform_rotation.T + transform_translation
    residual = np.linalg.norm(xyz[indices[common]]-keyframes[common, 1:4], axis=1)
    if residual.max() > .01:
        raise ValueError(f"Camera/keyframe coordinates disagree by {residual.max():.3f} m; "
                         "check that both files belong to the same run, or use --keyframes")
    return xyz, float(residual.max())


def path_with_gaps(stamps, xyz, max_gap):
    """Leave tracking gaps open rather than drawing invented connecting lines."""
    gaps = np.flatnonzero(np.diff(stamps) > max_gap) + 1
    return np.insert(xyz, gaps, np.nan, axis=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", nargs="?", type=Path, default=DEFAULT_RUN, help="saved SLAM result directory")
    parser.add_argument("--pcd", type=Path, help="override the point cloud path")
    parser.add_argument("--keyframes", action="store_true", help="plot optimized keyframe poses instead of camera frames")
    parser.add_argument("--save", type=Path, help="PNG output (default: RUN/map_trajectory.png)")
    parser.add_argument("--no-show", action="store_true", help="save PNG without opening a window")
    parser.add_argument("--native-axes", action="store_true", help="display native X/Y/Z; default: X/Z/-Y for a stereo camera")
    parser.add_argument("--max-points", type=int, default=100000, help="point display limit (default: 100000; 0: all)")
    parser.add_argument("--fit-percentile", type=float, default=1,
                        help="initial map bounds use this percentile at each tail (default: 1; 0: full extent)")
    parser.add_argument("--max-gap", type=float, default=.5, help="break the trajectory across gaps over this many seconds")
    parser.add_argument("--elev", type=float, default=26, help="initial viewing elevation in degrees")
    parser.add_argument("--azim", type=float, default=-65, help="initial viewing azimuth in degrees")
    args = parser.parse_args()
    if args.max_points < 0 or not np.isfinite(args.max_gap) or args.max_gap <= 0:
        parser.error("--max-points must be nonnegative and --max-gap must be finite and positive")
    if not np.isfinite(args.fit_percentile) or not 0 <= args.fit_percentile < 50:
        parser.error("--fit-percentile must be finite and between 0 (inclusive) and 50 (exclusive)")
    run = args.run.expanduser().resolve()
    cloud = args.pcd.expanduser().resolve() if args.pcd else next(
        (path for path in (run/"Map_color.pcd", run/"Map.pcd") if path.is_file()), None)
    if cloud is None or not cloud.is_file():
        parser.error("No Map_color.pcd/Map.pcd found; export the atlas to PCD first, or supply --pcd")
    keyframes = read_trajectory(run/"KeyFrameTrajectory.txt")
    use_camera = not args.keyframes and (run/"CameraTrajectory.txt").is_file()
    if use_camera:
        poses = read_trajectory(run/"CameraTrajectory.txt")
        path, residual = camera_in_map_frame(poses, keyframes)
        print(f"Shared camera/keyframe position check: max {residual:.8f} m", flush=True)
    else:
        poses, path = keyframes, keyframes[:, 1:4]
    points, rgb = read_pcd(cloud)
    total_points = len(points)
    if args.max_points and len(points) > args.max_points:
        selected = np.linspace(0, len(points)-1, args.max_points, dtype=int)
        points = points[selected]
        if rgb is not None:
            rgb = rgb[selected]
    if not args.native_axes:
        # A rigid display rotation puts camera -Y upward; it does not infer gravity.
        points = points[:, [0, 2, 1]] * [1, 1, -1]
        path = path[:, [0, 2, 1]] * [1, 1, -1]

    # Keep Matplotlib's cache inside a writable temporary directory on this host.
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "decxin_matplotlib"))
    import matplotlib
    if args.no_show or not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig = plt.figure(figsize=(12, 9), facecolor="white")
    ax = fig.add_subplot(111, projection="3d", computed_zorder=False)
    ax.scatter(*points.T, c=rgb if rgb is not None else "#7c8fa1", s=2,
               alpha=.65, depthshade=False, linewidths=0, zorder=1)
    trace = path_with_gaps(poses[:, 0], path, args.max_gap)
    ax.plot(*trace.T, color="white", linewidth=3.8, zorder=3)
    label = "Camera trajectory" if use_camera else "Keyframe trajectory"
    ax.plot(*trace.T, color="#e74720", linewidth=1.8, label=label, zorder=4)
    ax.scatter(*path[0], s=85, color="#12a05c", edgecolors="white", linewidths=1.2, zorder=6)
    ax.scatter(*path[-1], s=90, color="#9d25c5", marker="X", edgecolors="white", linewidths=1, zorder=6)
    # Only the initial view bounds ignore distant outliers; all points remain
    # in the plotted cloud, and the complete trajectory determines its bounds.
    map_bounds = np.percentile(points, [args.fit_percentile, 100-args.fit_percentile], axis=0)
    bounds = np.vstack([map_bounds, path])
    lower, upper = bounds.min(axis=0), bounds.max(axis=0)
    extent = np.maximum(upper-lower, .1)
    padding = extent * .04
    ax.set_xlim(lower[0]-padding[0], upper[0]+padding[0])
    ax.set_ylim(lower[1]-padding[1], upper[1]+padding[1])
    ax.set_zlim(lower[2]-padding[2], upper[2]+padding[2])
    ax.set_box_aspect(extent)
    labels = ("X (m)", "Y (m)", "Z (m)") if args.native_axes else ("X (m)", "Z (m)", "-Y (m)")
    ax.set_xlabel(labels[0], labelpad=10)
    ax.set_ylabel(labels[1], labelpad=10)
    ax.set_zlabel(labels[2], labelpad=10)
    ax.view_init(elev=args.elev, azim=args.azim)
    ax.set_title(f"DECXIN map + {label.lower()}\n"
                 f"{total_points:,} map points · {len(poses):,} poses", fontsize=15, pad=18)
    handles = [Line2D([], [], color="gray", marker=".", linestyle="none", markersize=7, label="Point map"),
               Line2D([], [], color="#e74720", linewidth=2, label=label),
               Line2D([], [], color="#12a05c", marker="o", linestyle="none", label="Start"),
               Line2D([], [], color="#9d25c5", marker="X", linestyle="none", label="End")]
    ax.legend(handles=handles, loc="upper right", framealpha=.95)
    view_note = (f"Initial map bounds: {args.fit_percentile:g}–{100-args.fit_percentile:g} percentiles; "
                 "complete trajectory. Use --fit-percentile 0 for full map extent.")
    fig.text(.5, .052, view_note, ha="center", fontsize=8, color=".35")
    fig.text(.5, .025, "\n".join(textwrap.wrap(run.name, 110)), ha="center", fontsize=8, color=".35")
    fig.subplots_adjust(left=.02, right=.95, bottom=.11, top=.88)
    output = (args.save or run/"map_trajectory.png").expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180, facecolor="white")
    print(f"Map: {cloud}\nTrajectory: {len(poses)} poses; tracking gaps >{args.max_gap:g}s left open\n"
          f"Saved overlay: {output}", flush=True)
    if not args.no_show and matplotlib.get_backend().lower() != "agg":
        print("Drag to rotate; use the toolbar to zoom and save the current view. Close the window to exit.", flush=True)
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError) as error:
        raise SystemExit(f"Error: {error}") from error
