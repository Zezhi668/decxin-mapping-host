#!/usr/bin/env python3
"""Expose tracking/map health without interpreting feature count as tracking success."""
import argparse
import difflib
import shutil
from pathlib import Path
from invalidate_orbslam3_objects import invalidate

WORKSPACE = Path(__file__).resolve().parents[1]
MARKER = "DECXIN: tracking diagnostics"
FRAME_MARKER = "DECXIN: diagnostic frame validity"


def replace_once(source, before, after, description):
    if source.count(before) != 1:
        raise ValueError(f"Unexpected {description}; refusing a partial diagnostics patch")
    return source.replace(before, after)


def prepare(root):
    edits = {}
    header = root / "include/System.h"
    original = header.read_text()
    if MARKER not in original:
        anchor = "    int GetTrackingState();"
        if original.count(anchor) != 1:
            raise ValueError("Unexpected System tracking interface")
        addition = '''    // DECXIN: tracking diagnostics. Call on the tracking thread after TrackStereo.
    struct TrackingDiagnostics {
        unsigned long map_id = 0, init_kf_id = 0;
        unsigned long keyframes = 0, map_points = 0;
        unsigned long stereo_depths = 0, tracked_inliers = 0;
        bool imu_initialized = false, imu_ba1 = false, imu_ba2 = false;
        bool reset_pending = false;
    };
    TrackingDiagnostics GetTrackingDiagnostics();

'''
        edits[header] = (original, original.replace(anchor, addition + anchor))

    source = root / "src/System.cc"
    original = source.read_text()
    if MARKER not in original:
        anchor = "double System::GetTimeFromIMUInit()"
        if original.count(anchor) != 1:
            raise ValueError("Unexpected System diagnostics location")
        addition = '''// DECXIN: diagnostic helper is source-only; the existing Tracking ABI is unchanged.
int DecxinCurrentFrameInliers(Tracking* tracker);

// DECXIN: tracking diagnostics; frame data is owned by the calling tracking thread.
System::TrackingDiagnostics System::GetTrackingDiagnostics()
{
    TrackingDiagnostics health;
    {
        unique_lock<mutex> lock(mMutexReset);
        health.reset_pending = mbReset || mbResetActiveMap;
    }
    const Frame& frame = mpTracker->mCurrentFrame;
    for(float depth : frame.mvDepth)
        if(depth > 0 && std::isfinite(depth)) ++health.stereo_depths;
    health.tracked_inliers = DecxinCurrentFrameInliers(mpTracker);
    Map* map = mpAtlas->GetCurrentMap();
    if(map)
    {
        health.map_id = map->GetId();
        health.init_kf_id = map->GetInitKFid();
        health.keyframes = map->KeyFramesInMap();
        health.map_points = map->MapPointsInMap();
        health.imu_initialized = map->isImuInitialized();
        health.imu_ba1 = map->GetIniertialBA1();
        health.imu_ba2 = map->GetIniertialBA2();
    }
    return health;
}

'''
        edits[source] = (original, original.replace(anchor, addition + anchor))
    elif "DecxinCurrentFrameInliers(mpTracker)" not in original:
        before = '''    for(size_t i = 0; i < frame.mvpMapPoints.size(); ++i)
        if(frame.mvpMapPoints[i] && i < frame.mvbOutlier.size() && !frame.mvbOutlier[i])
            ++health.tracked_inliers;'''
        changed = replace_once(original, before,
                               "    health.tracked_inliers = DecxinCurrentFrameInliers(mpTracker);",
                               "diagnostic inlier counter")
        anchor = "// DECXIN: tracking diagnostics; frame data is owned by the calling tracking thread."
        changed = replace_once(changed, anchor,
                               "// DECXIN: diagnostic helper is source-only; the existing Tracking ABI is unchanged.\n"
                               "int DecxinCurrentFrameInliers(Tracking* tracker);\n\n" + anchor,
                               "diagnostic helper declaration")
        edits[source] = (original, changed)
    elif (original.count("int DecxinCurrentFrameInliers(Tracking* tracker);") != 1 or
          original.count("DecxinCurrentFrameInliers(mpTracker)") != 1 or
          "++health.tracked_inliers" in original):
        raise ValueError("Incomplete diagnostic helper declaration")

    source = root / "src/Tracking.cc"
    original = source.read_text()
    if FRAME_MARKER not in original:
        anchor = "namespace ORB_SLAM3\n{\n"
        addition = '''// DECXIN: diagnostic frame validity is local to the calling tracking thread.
// Do not clear mnMatchesInliers: Local Mapping uses its last result to select BA.
namespace {
struct DecxinDiagnosticFrame {
    const Tracking* owner;
    unsigned long frame_id;
    double timestamp;
    bool local_map_tracked;
};
thread_local DecxinDiagnosticFrame decxinDiagnosticFrame = {};
}

int DecxinCurrentFrameInliers(Tracking* tracker)
{
    const Frame& frame = tracker->mCurrentFrame;
    if(decxinDiagnosticFrame.owner != tracker || !decxinDiagnosticFrame.local_map_tracked ||
       decxinDiagnosticFrame.frame_id != frame.mnId ||
       decxinDiagnosticFrame.timestamp != frame.mTimeStamp)
        return 0;
    const int inliers = tracker->GetMatchesInliers();
    return inliers > 0 ? inliers : 0;
}

'''
        changed = replace_once(original, anchor, anchor + addition, "Tracking namespace")
        anchor = "void Tracking::Track()\n{\n"
        changed = replace_once(changed, anchor, anchor +
                               "    decxinDiagnosticFrame = {this, mCurrentFrame.mnId, mCurrentFrame.mTimeStamp, false};\n",
                               "tracking frame entry")
        before = '''            if(bOK)
            {
                bOK = TrackLocalMap();

            }'''
        after = '''            if(bOK)
            {
                bOK = TrackLocalMap();
                decxinDiagnosticFrame = {this, mCurrentFrame.mnId, mCurrentFrame.mTimeStamp, true};

            }'''
        changed = replace_once(changed, before, after, "mapping local-map tracking")
        before = '''            if(bOK && !mbVO)
                bOK = TrackLocalMap();'''
        after = '''            if(bOK && !mbVO)
            {
                bOK = TrackLocalMap();
                decxinDiagnosticFrame = {this, mCurrentFrame.mnId, mCurrentFrame.mTimeStamp, true};
            }'''
        changed = replace_once(changed, before, after, "localization local-map tracking")
        edits[source] = (original, changed)
    elif (original.count("decxinDiagnosticFrame = {this, mCurrentFrame.mnId, mCurrentFrame.mTimeStamp, false};") != 1 or
          original.count("decxinDiagnosticFrame = {this, mCurrentFrame.mnId, mCurrentFrame.mTimeStamp, true};") != 2 or
          original.count("int DecxinCurrentFrameInliers(Tracking* tracker)") != 1):
        raise ValueError("Incomplete diagnostic frame validity patch")
    return edits


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "ORB_SLAM3")
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    edits = prepare(args.root)
    if args.apply:
        backups = WORKSPACE / "backups/pre_diagnostics_ORB_SLAM3"
        backups.mkdir(parents=True, exist_ok=True)
        for path, (_, changed) in edits.items():
            backup = backups / path.name
            if not backup.exists():
                shutil.copy2(path, backup)
            path.write_text(changed)
            print(f"Patched {path}; original: {backup}")
        for path in invalidate(args.root, edits):
            print(f"Invalidated stale build object: {path}")
    elif edits:
        patch = WORKSPACE / "tools/orbslam3_diagnostics.patch"
        patch.write_text("".join("".join(difflib.unified_diff(
            before.splitlines(True), after.splitlines(True),
            fromfile="a/" + str(path.relative_to(args.root)),
            tofile="b/" + str(path.relative_to(args.root))))
            for path, (before, after) in edits.items()))
        print(f"Staged {patch}")
    else:
        print("ORB-SLAM3 diagnostics patch already present")
