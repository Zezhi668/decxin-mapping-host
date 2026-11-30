"""Metric stereo geometry. All world coordinates remain in the frozen ORB map."""
from __future__ import annotations

import cv2
import numpy as np


CV_FROM_GL = np.diag([1., -1., -1., 1.])


def quaternion_matrix(q):
    q = np.asarray(q, dtype=np.float64)
    if not np.isfinite(q).all() or abs(np.linalg.norm(q) - 1) > .01:
        raise ValueError("Invalid camera quaternion")
    x, y, z, w = q / np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def backproject(depth, K):
    y, x = np.indices(depth.shape, dtype=np.float32)
    return np.stack(((x-K[0, 2])*depth/K[0, 0],
                     (y-K[1, 2])*depth/K[1, 1], depth), -1)


def right_camera(Twc, baseline):
    relative = np.eye(4)
    relative[0, 3] = baseline
    return Twc @ relative


def stereo_depth(d_left, d_right, K, baseline, near=.25, far=10., pixel_error=1.):
    """d_right is positive right disparity, computed using flipped/swapped views."""
    h, w = d_left.shape
    y, x = np.indices((h, w), dtype=np.float32)
    outputs = []
    for disp, other, sign in [(d_left, d_right, -1), (d_right, d_left, 1)]:
        u = x + sign * disp
        matched = cv2.remap(other.astype(np.float32), u.astype(np.float32), y,
                            cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        valid = (np.isfinite(disp) & (disp > 0) & (u >= 0) & (u <= w-1)
                 & np.isfinite(matched) & (matched > 0)
                 & (np.abs(disp-matched) <= np.maximum(pixel_error, .02*disp)))
        depth = np.divide(K[0, 0]*baseline, disp, out=np.zeros_like(disp), where=disp > 0)
        valid &= np.isfinite(depth) & (depth >= near) & (depth <= far)
        outputs.append(np.where(valid, depth, 0).astype(np.float32))
    return outputs


def multiview_filter(depth, Twc, neighbors, K, minimum_support=1,
                     absolute_tolerance=.04, relative_tolerance=.03):
    """Require independent temporal support; occluded points are not free-space evidence.

    neighbors contains (depth, Twc) from OTHER timestamps. Stereo agreement was
    checked separately. Reject points contradicted by any visible neighboring view.
    """
    xyz = backproject(depth, K)
    support = np.zeros(depth.shape, np.uint8)
    conflict = np.zeros(depth.shape, bool)
    h, w = depth.shape
    for other, T_other in neighbors:
        relative = np.linalg.inv(T_other) @ Twc
        p = xyz @ relative[:3, :3].T + relative[:3, 3]
        z = p[..., 2]
        u = (K[0, 0]*p[..., 0]/np.maximum(z, 1e-6)+K[0, 2]).astype(np.float32)
        v = (K[1, 1]*p[..., 1]/np.maximum(z, 1e-6)+K[1, 2]).astype(np.float32)
        observed = cv2.remap(other, u, v, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
        visible = ((depth > 0) & (z > 0) & (u >= 1) & (u < w-2)
                   & (v >= 1) & (v < h-2) & (observed > 0))
        tolerance = absolute_tolerance + relative_tolerance*z
        support += (visible & (np.abs(z-observed) <= tolerance)).astype(np.uint8)
        conflict |= visible & (observed > z+tolerance)
    keep = (depth > 0) & (support >= minimum_support) & ~conflict
    return np.where(keep, depth, 0).astype(np.float32), support


def overlap_neighbors(depth, Twc, poses, index, K, excluded=(), minimum_baseline=.025,
                      maximum_baseline=1.5, maximum_angle_degrees=60.,
                      minimum_overlap=.4, maximum_neighbors=6):
    """Find nearby-in-time views with geometric support, including distant indices.

    A stopped camera can create many consecutive keyframes with no useful
    baseline. Searching only two indices away then discards otherwise valid
    stereo depth. Search the selected trajectory while keeping explicit motion,
    viewing-angle and projected-overlap limits. Excluded validation exposures
    cannot support training geometry. Overlap is a candidate check; measured
    neighboring depth still decides support in ``multiview_filter``.
    """
    if (not 0 < minimum_baseline <= maximum_baseline or maximum_neighbors < 1
            or not 0 <= maximum_angle_degrees <= 180 or not 0 < minimum_overlap <= 1):
        raise ValueError('Invalid multiview neighbor limits')
    sample = backproject(depth, K)[::16, ::16].reshape(-1, 3)
    sample = sample[np.isfinite(sample).all(axis=1) & (sample[:, 2] > 0)]
    if not len(sample):
        return []
    excluded = set(excluded)
    h, w = depth.shape
    accepted = []
    for j in sorted(range(len(poses)), key=lambda j: (abs(j-index), j)):
        if j == index or j in excluded:
            continue
        other = poses[j]
        distance = np.linalg.norm(other[:3, 3]-Twc[:3, 3])
        if not minimum_baseline <= distance <= maximum_baseline:
            continue
        relative = np.linalg.inv(other) @ Twc
        angle = np.degrees(np.arccos(np.clip((np.trace(relative[:3, :3])-1)/2, -1, 1)))
        if angle > maximum_angle_degrees:
            continue
        p = sample @ relative[:3, :3].T + relative[:3, 3]
        z = p[:, 2]
        u = K[0, 0]*p[:, 0]/np.maximum(z, 1e-6)+K[0, 2]
        v = K[1, 1]*p[:, 1]/np.maximum(z, 1e-6)+K[1, 2]
        overlap = np.mean((z > 0) & (u >= 1) & (u < w-2) & (v >= 1) & (v < h-2))
        if overlap < minimum_overlap:
            continue
        accepted.append(j)
        if len(accepted) == maximum_neighbors:
            break
    return accepted


def depth_normals(depth, K):
    """Camera-facing normals in OpenGL camera axes, plus a valid-neighborhood mask."""
    p = backproject(depth, K)
    du = p[1:-1, 2:] - p[1:-1, :-2]
    dv = p[2:, 1:-1] - p[:-2, 1:-1]
    n = np.cross(dv, du)
    length = np.linalg.norm(n, axis=-1, keepdims=True)
    n /= np.maximum(length, 1e-8)
    n *= np.array([1., -1., -1.])
    valid = cv2.erode((depth > 0).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    # Exclude normals spanning a depth discontinuity.
    high = cv2.dilate(depth, np.ones((3, 3), np.uint8))
    low = cv2.erode(np.where(depth > 0, depth, 1e6), np.ones((3, 3), np.uint8))
    valid &= high-low < .03 + .03*depth
    normals = np.zeros((*depth.shape, 3), np.float32)
    normals[1:-1, 1:-1] = n
    normals[~valid] = 0
    return normals, valid
