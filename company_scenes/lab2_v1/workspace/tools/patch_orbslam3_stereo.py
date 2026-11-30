#!/usr/bin/env python3
"""Stage/apply deterministic pinhole stereo matching without relaxing its gates."""
import argparse
import difflib
import shutil
from pathlib import Path

from invalidate_orbslam3_objects import invalidate

WORKSPACE = Path(__file__).resolve().parents[1]
MARKER = "DECXIN: initialize the per-frame stereo baseline before matching"


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Unexpected Frame.cc stereo matcher: {old.splitlines()[0]}")
    return source.replace(old, new, 1)


def prepare(root):
    path = root / "src/Frame.cc"
    original = path.read_text()
    if MARKER in original:
        markers = (
            "const float maxD = mK.at<float>(0,0);",
            "if(vDistIdx.empty())",
            "if(vDistIdx[i].first==0 || vDistIdx[i].first<thDist)",
        )
        if not all(marker in original for marker in markers):
            raise ValueError("Incomplete stereo matcher patch; refusing to skip it")
        return {}
    changed = replace_once(original, "    ComputeStereoMatches();", """    // DECXIN: initialize the per-frame stereo baseline before matching.
    // The shared fx and mb were previously initialized only after this call.
    mb = mbf / mK.at<float>(0,0);
    ComputeStereoMatches();""")
    changed = replace_once(changed, """    const float minZ = mb;
    const float minD = 0;
    const float maxD = mbf/minZ;""", """    const float minD = 0;
    // minZ is the physical baseline, so bf/minZ equals calibrated fx.
    // Use this frame's calibration, independent of shared fx or stale mb.
    const float maxD = mK.at<float>(0,0);""")
    changed = replace_once(changed, """    sort(vDistIdx.begin(),vDistIdx.end());
    const float median = vDistIdx[vDistIdx.size()/2].first;""", """    // No accepted correspondences is normal for an occluded/blank right eye.
    if(vDistIdx.empty())
        return;

    sort(vDistIdx.begin(),vDistIdx.end());
    const float median = vDistIdx[vDistIdx.size()/2].first;""")
    changed = replace_once(changed, """        if(vDistIdx[i].first<thDist)
            break;""", """        // A zero SAD is an exact match even when the median is also zero.
        if(vDistIdx[i].first==0 || vDistIdx[i].first<thDist)
            break;""")
    return {path: (original, changed)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "ORB_SLAM3")
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    edits = prepare(args.root)
    if not edits:
        print("ORB-SLAM3 stereo matcher patch already present")
    elif args.apply:
        backups = WORKSPACE / "backups/pre_stereo_matcher_ORB_SLAM3"
        backups.mkdir(parents=True, exist_ok=True)
        for path, (_, changed) in edits.items():
            backup = backups / path.name
            if not backup.exists():
                shutil.copy2(path, backup)
            path.write_text(changed)
            print(f"Patched {path}; original: {backup}")
        for path in invalidate(args.root, edits):
            print(f"Invalidated stale build object: {path}")
    else:
        patch = WORKSPACE / "tools/orbslam3_stereo.patch"
        patch.write_text("".join("".join(difflib.unified_diff(
            before.splitlines(True), after.splitlines(True),
            fromfile="a/" + str(path.relative_to(args.root)),
            tofile="b/" + str(path.relative_to(args.root))))
            for path, (before, after) in edits.items()))
        print(f"Staged {patch}; --apply changes only src/Frame.cc")


if __name__ == "__main__":
    main()
