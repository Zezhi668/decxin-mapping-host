#!/usr/bin/env python3
"""Stage/apply the ORB-SLAM3 worker-join fix; keep original source backups."""
import argparse
import difflib
import shutil
from pathlib import Path
from invalidate_orbslam3_objects import invalidate

WORKSPACE = Path(__file__).resolve().parents[1]
MARKER = "DECXIN: join workers before export"


def prepare(root):
    edits = {}
    system = root / "src/System.cc"
    original = system.read_text()
    if MARKER not in original:
        begin = original.index("    /*if(mpViewer)", original.index("void System::Shutdown()"))
        end = original.index("    if(!mStrSaveAtlasToFile.empty())", begin)
        replacement = '''    // DECXIN: join workers before export or destruction of the ROS node.
    // Flags alone are insufficient: a worker may still access virtual objects
    // and map data while trajectories are being saved or libraries unload.
    if(mpViewer)
        mpViewer->RequestFinish();
    if(mptLocalMapping && mptLocalMapping->joinable())
        mptLocalMapping->join();
    if(mptLoopClosing && mptLoopClosing->joinable())
        mptLoopClosing->join();
    if(mpViewer && mptViewer && mptViewer->joinable() &&
       mptViewer->get_id() != std::this_thread::get_id())
        mptViewer->join();

'''
        edits[system] = (original, original[:begin] + replacement + original[end:])
    elif "mptViewer->get_id() != std::this_thread::get_id()" not in original:
        # The viewer's Stop button also calls Shutdown. It cannot join its
        # own thread; main joins that thread later when the ROS node stops.
        old = "    if(mpViewer && mptViewer && mptViewer->joinable())\n        mptViewer->join();"
        new = ("    if(mpViewer && mptViewer && mptViewer->joinable() &&\n"
               "       mptViewer->get_id() != std::this_thread::get_id())\n        mptViewer->join();")
        if original.count(old) != 1:
            raise ValueError("Unexpected viewer join code")
        edits[system] = (original, original.replace(old, new))

    loop = root / "src/LoopClosing.cc"
    original = loop.read_text()
    if MARKER not in original:
        old = '''            mpThreadGBA->detach();
            delete mpThreadGBA;'''
        if original.count(old) != 3:
            raise ValueError("Unexpected ORB-SLAM3 GBA cancellation code; refusing a partial patch")
        changed = original.replace(old, '''            // DECXIN: cancelled GBA must finish before another can start.
            // Release mMutexGBA so the worker can finish its final map update.
            lock.unlock();
            if(mpThreadGBA->joinable()) mpThreadGBA->join();
            delete mpThreadGBA;
            mpThreadGBA = NULL;''')
        run_end = '''    SetFinish();
}

void LoopClosing::InsertKeyFrame'''
        if changed.count(run_end) != 1:
            raise ValueError("Unexpected LoopClosing::Run finish code")
        changed = changed.replace(run_end, '''    // DECXIN: join workers before export, including active global BA.
    {
        unique_lock<mutex> lock(mMutexGBA);
        mbStopGBA = true;
    }
    if(mpThreadGBA)
    {
        if(mpThreadGBA->joinable()) mpThreadGBA->join();
        delete mpThreadGBA;
        mpThreadGBA = NULL;
    }
    SetFinish();
}

void LoopClosing::InsertKeyFrame''')
        edits[loop] = (original, changed)
    return edits


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "ORB_SLAM3")
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    edits = prepare(args.root)
    if not edits:
        print("ORB-SLAM3 shutdown patch already present")
    elif args.apply:
        backups = WORKSPACE / "backups/pre_fix_ORB_SLAM3"
        backups.mkdir(parents=True, exist_ok=True)
        for path, (_, changed) in edits.items():
            backup = backups / path.name
            if not backup.exists(): shutil.copy2(path, backup)
            path.write_text(changed)
            print(f"Patched {path}; original: {backup}")
        for path in invalidate(args.root, edits):
            print(f"Invalidated stale build object: {path}")
    else:
        patch = WORKSPACE / "tools/orbslam3_shutdown.patch"
        patch.write_text("".join("".join(difflib.unified_diff(
            before.splitlines(True), after.splitlines(True),
            fromfile="a/" + str(path.relative_to(args.root)),
            tofile="b/" + str(path.relative_to(args.root))))
            for path, (before, after) in edits.items()))
        print(f"Staged {patch}; --apply writes only the two source files and their backups")
