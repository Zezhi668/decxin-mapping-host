"""Generate rectified left and right metric depth for DN-Splatter with OpenCV StereoSGBM."""
import argparse
import fcntl
import json
from pathlib import Path

import cv2
import numpy as np

from geometry import stereo_depth
from prepare_dataset import save_json, sha256


def read_gray(path, shape):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None or image.shape[:2] != shape:
        raise ValueError(f"Expected a rectified image of size {shape[1]} x {shape[0]} at {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def generate(dataset, selection):
    raw = dataset / "raw_depth"
    status = dataset / "DepthStatus.json"
    inputs = dataset / "DepthInput.json"
    height, width = selection["height"], selection["width"]
    block_size = 5
    disparities = min(96, ((width - block_size) // 16) * 16)
    if disparities < 16 or height < block_size:
        raise ValueError("Rectified images are too small for StereoSGBM")
    options = dict(numDisparities=disparities, blockSize=block_size, P1=200, P2=800,
                   uniquenessRatio=10, speckleWindowSize=100, speckleRange=2,
                   disp12MaxDiff=1, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    settings = dict(selection_sha256=sha256(dataset / "selection.json"), backend="sgbm",
                    model="OpenCV StereoSGBM 3-way", opencv_version=cv2.__version__,
                    num_disparities=disparities, matcher=options, left_right_check=True,
                    near_m=.25, far_m=10.)
    if status.exists():
        raise ValueError("Depth is already complete. Choose a new experiment to rebuild it.")
    if inputs.exists():
        if json.loads(inputs.read_text()) != settings:
            raise ValueError("Existing depth inputs belong to another selection or matcher")
    elif any(raw.glob("*.npy")):
        raise ValueError("Existing depth maps have no input manifest")
    save_json(inputs, settings)
    left_matcher = cv2.StereoSGBM_create(minDisparity=0, **options)
    right_matcher = cv2.StereoSGBM_create(minDisparity=-disparities, **options)
    intrinsics = np.asarray(selection["K"])
    frames = selection["frames"]
    stats = []
    for index, frame in enumerate(frames, 1):
        left = read_gray(frame["left"], (height, width))
        right = read_gray(frame["right"], (height, width))
        dl = left_matcher.compute(left, right).astype(np.float32) / 16
        dr = right_matcher.compute(right, left).astype(np.float32) / 16
        dl = np.maximum(dl, 0)
        dr = np.where((dr >= -disparities) & (dr < 0), -dr, 0)
        depths = stereo_depth(dl, dr, intrinsics, selection["baseline_m"], settings["near_m"], settings["far_m"])
        for side, depth in zip(("left", "right"), depths):
            path = raw / f"{frame['id']}_{side}.npy"
            temporary = path.with_suffix(".tmp")
            with temporary.open("wb") as stream:
                np.save(stream, depth, allow_pickle=False)
            temporary.replace(path)
        stats.append(dict(id=frame["id"], valid_fraction=[float(np.mean(d > 0)) for d in depths]))
        if index % 25 == 0 or index == len(frames):
            print(f"StereoSGBM depth {index}/{len(frames)}", flush=True)
    if not stats or np.mean([row["valid_fraction"][0] for row in stats]) < .01:
        raise ValueError("Insufficient valid stereo depth. Check calibration and rectification.")
    save_json(status, dict(**settings, keyframes=len(stats), views=2*len(stats), frames=stats))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="Experiment dataset directory created by prepare_dataset.py select")
    args = parser.parse_args()
    cv2.setNumThreads(4)
    with (args.dataset / "selection.json").open() as selection:
        fcntl.flock(selection, fcntl.LOCK_EX)
        generate(args.dataset, json.load(selection))


if __name__ == "__main__":
    main()
