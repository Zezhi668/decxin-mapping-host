#!/usr/bin/env python3
"""Stage/apply coordinated ORB-SLAM3 IMU reset; preserve motion rejection."""
import argparse
import difflib
import importlib.util
import shutil
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[1]
MARKER = "DECXIN: latch IMU failure until the tracking thread requests reset"


def invalidate_objects(root, changed):
    spec = importlib.util.spec_from_file_location(
        "orbslam3_object_invalidation", WORKSPACE / "tools/invalidate_orbslam3_objects.py")
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    helper.invalidate(root, changed)


def replace_once(text, old, new, description):
    if text.count(old) != 1:
        raise ValueError(f"Unexpected {description}; refusing a partial patch")
    return text.replace(old, new)


def prepare(root):
    root = Path(root)
    header = root / "include/LocalMapping.h"
    source = root / "src/LocalMapping.cc"
    before_h, before_cc = header.read_text(), source.read_text()
    declarations = (
        "std::atomic<bool> mbBadImu{false};",
        "std::atomic<bool> mbResetRequested;",
        "std::atomic<bool> mbResetRequestedActiveMap;",
    )
    if MARKER in before_cc:
        if not all(value in before_h for value in declarations):
            raise ValueError("IMU-reset source/header patch is incomplete")
        if "// DECXIN: service blocking reset requests even while paused." not in before_cc:
            raise ValueError("IMU-reset paused-worker patch is incomplete")
        return {}

    changed_h = replace_once(before_h, "#include <mutex>",
                             "#include <mutex>\n#include <atomic>", "LocalMapping includes")
    for old, new in zip(("bool mbBadImu;", "bool mbResetRequested;",
                         "bool mbResetRequestedActiveMap;"), declarations):
        changed_h = replace_once(changed_h, old, new, f"{old} declaration")

    old = '''                                cout << "Not enough motion for initializing. Reseting..." << endl;
                                unique_lock<mutex> lock(mMutexReset);
                                mbResetRequestedActiveMap = true;
                                mpMapToReset = mpCurrentKeyFrame->GetMap();
                                mbBadImu = true;'''
    new = '''                                cout << "Not enough motion for initializing. Requesting coordinated map reset..."
                                     << " translation=" << dist << "m, initialization=" << mTinit << "s" << endl;
                                // DECXIN: latch IMU failure until the tracking thread requests reset.
                                // A mapper-only reset clears this notification before Tracking can
                                // see it, while leaving the map's IMU-initialized state intact.
                                mbBadImu = true;'''
    changed_cc = replace_once(before_cc, old, new, "low-motion rejection")
    changed_cc = replace_once(changed_cc, "else if(Stop() && !mbBadImu)",
                              "else if(!mbBadImu && Stop())", "mapper stop guard")
    old = '''            while(isStopped() && !CheckFinish())
            {
                usleep(3000);
            }'''
    new = '''            while(isStopped() && !CheckFinish())
            {
                // DECXIN: service blocking reset requests even while paused.
                ResetIfRequested();
                usleep(3000);
            }'''
    changed_cc = replace_once(changed_cc, old, new, "paused mapper loop")
    return {header: (before_h, changed_h), source: (before_cc, changed_cc)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "ORB_SLAM3")
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--force-recompile", action="store_true",
                        help="With --apply, invalidate affected objects even if source is already patched")
    args = parser.parse_args()
    if args.force_recompile and not args.apply:
        parser.error("--force-recompile requires --apply")
    edits = prepare(args.root)
    if not edits:
        print("ORB-SLAM3 IMU reset patch already present")
        if args.force_recompile:
            invalidate_objects(args.root, ("include/LocalMapping.h", "src/LocalMapping.cc"))
    elif args.apply:
        backups = WORKSPACE / "backups/pre_fix_ORB_SLAM3_imu_reset"
        for path in edits:
            backup = backups / path.relative_to(args.root)
            backup.parent.mkdir(parents=True, exist_ok=True)
            if not backup.exists():
                shutil.copy2(path, backup)
        for path, (_, changed) in edits.items():
            path.write_text(changed)
            print(f"Patched {path}; original: {backups / path.relative_to(args.root)}")
        invalidate_objects(args.root, edits)
    else:
        patch = WORKSPACE / "tools/orbslam3_imu_reset.patch"
        patch.write_text("".join("".join(difflib.unified_diff(
            before.splitlines(True), after.splitlines(True),
            fromfile="a/" + str(path.relative_to(args.root)),
            tofile="b/" + str(path.relative_to(args.root))))
            for path, (before, after) in edits.items()))
        print(f"Staged {patch}; --apply writes only the mapper header/source and their backups")


if __name__ == "__main__":
    main()
