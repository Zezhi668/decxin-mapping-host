#!/usr/bin/env python3
"""Fix invalidated iterators during native atlas export; retain source backups."""
import argparse
import difflib
from pathlib import Path
import shutil

from invalidate_orbslam3_objects import invalidate

WORKSPACE = Path(__file__).resolve().parents[1]
MARKER = "DECXIN: atlas save iterates stable snapshots"


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError("Unexpected ORB-SLAM3 atlas-save source; refusing partial patch")
    return text.replace(old, new)


def prepare(root):
    edits = {}
    path = root / "src/Map.cc"
    original = path.read_text()
    if MARKER not in original:
        begin = original.index("void Map::PreSave(")
        end = original.index("void Map::PostLoad(", begin)
        part = original[begin:end]
        if part.count("for(MapPoint* pMPi : mspMapPoints)") != 2:
            raise ValueError("Unexpected Map::PreSave point loops")
        part = replace_once(part, "    int nMPWithoutObs = 0;", """    // DECXIN: atlas save iterates stable snapshots. EraseObservation may
    // mark a point bad and remove it from mspMapPoints while saving.
    const std::vector<MapPoint*> save_points(mspMapPoints.begin(), mspMapPoints.end());
    int nMPWithoutObs = 0;""")
        part = part.replace("for(MapPoint* pMPi : mspMapPoints)", "for(MapPoint* pMPi : save_points)")
        part = replace_once(part, "if(it->first->GetMap() != this || it->first->isBad())",
                            "if(mspKeyFrames.count(it->first) == 0 || it->first->GetMap() != this || it->first->isBad())")
        part = replace_once(part, "                pMPi->EraseObservation(it->first);",
                            "                pMPi->EraseObservation(it->first);\n                if(pMPi->isBad()) break;")
        part = replace_once(part, """        mvpBackupMapPoints.push_back(pMPi);
        pMPi->PreSave(mspKeyFrames,mspMapPoints);""", """        pMPi->PreSave(mspKeyFrames,mspMapPoints);
        if(!pMPi->isBad() && mspMapPoints.count(pMPi))
            mvpBackupMapPoints.push_back(pMPi);""")
        edits[path] = original, original[:begin] + part + original[end:]

    path = root / "src/MapPoint.cc"
    original = path.read_text()
    if MARKER not in original:
        changed = replace_once(original, """            if(mpRefKF==pKF)
                mpRefKF=mObservations.begin()->first;""", """            if(mpRefKF==pKF)
                mpRefKF=mObservations.empty() ? nullptr : mObservations.begin()->first;""")
        begin = changed.index("void MapPoint::PreSave(")
        end = changed.index("void MapPoint::PostLoad(", begin)
        part = changed[begin:end]
        loop_begin = part.index("    // Save the id and position")
        loop_end = part.index("    // Save the id of the reference KF", loop_begin)
        part = part[:loop_begin] + """    // DECXIN: atlas save iterates stable snapshots. Erasing one observation
    // can also discard the point and clear all its remaining observations.
    const auto observations = GetObservations();
    for(const auto& observation : observations)
    {
        if(spKF.count(observation.first) == 0)
        {
            EraseObservation(observation.first);
            if(isBad()) return;
        }
    }
    // Serialize only the observations that survived cleanup.
    for(const auto& observation : GetObservations())
    {
        mBackupObservationsId1[observation.first->mnId] = get<0>(observation.second);
        mBackupObservationsId2[observation.first->mnId] = get<1>(observation.second);
    }

""" + part[loop_end:]
        part = replace_once(part, "    if(spKF.find(mpRefKF) != spKF.end())",
                            "    mBackupRefKFId = -1;\n    if(mpRefKF && spKF.find(mpRefKF) != spKF.end())")
        edits[path] = original, changed[:begin] + part + changed[end:]
    return edits


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "ORB_SLAM3")
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    edits = prepare(args.root)
    if not edits:
        print("ORB-SLAM3 atlas-save patch already present")
    elif args.apply:
        backups = WORKSPACE / "backups/pre_atlas_save_fix"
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
        patch = WORKSPACE / "tools/orbslam3_atlas_save.patch"
        patch.write_text("".join("".join(difflib.unified_diff(
            before.splitlines(True), after.splitlines(True),
            fromfile="a/" + str(path.relative_to(args.root)),
            tofile="b/" + str(path.relative_to(args.root))))
            for path, (before, after) in edits.items()))
        print(f"Staged {patch}; --apply updates only Map.cc and MapPoint.cc")
