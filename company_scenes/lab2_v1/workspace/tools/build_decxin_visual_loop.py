#!/usr/bin/env python3
"""Build an opt-in visual loop detector for stereo-inertial tracking.

Original ORB-SLAM3 files are read-only inputs. Reuse cached native objects only
after proving they relink to the exact original library, then replace just the
loop-closing object in a workspace-local library. No class layout is changed.
"""
import argparse
import difflib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile

WORKSPACE = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError('Unexpected ORB-SLAM3 source; refusing a partial visual-loop patch')
    return text.replace(old, new, 1)


def patch(text):
    text = replace_once(text, '#include "LoopClosing.h"',
        '#include "LoopClosing.h"\n#include "decxin_visual_loop_policy.hpp"')
    text = replace_once(text, '// DECXIN experiment: override only the inertial loop rotation limits.', '''bool DecxinVisualLoopsEnabled()
{
    static const bool enabled = std::getenv("ORB_SLAM3_VISUAL_LOOP_WITH_IMU") &&
        std::string(std::getenv("ORB_SLAM3_VISUAL_LOOP_WITH_IMU")) == "1";
    return enabled;
}
// DECXIN experiment: override only the inertial loop rotation limits.''')
    text = replace_once(text, '    mbFinished =false;\n', '''    mbFinished =false;
    const bool visualLoops = DecxinVisualLoopsEnabled();
    const double visualMaxYaw = InertialLoopLimit("ORB_SLAM3_VISUAL_LOOP_MAX_YAW_RAD", std::acos(-1.0)/9.0);
    // System starts this thread before wiring mpTracker; do not read it here.
    if (visualLoops)
    {
        std::ostringstream diagnostic;
        diagnostic << std::setprecision(17) << "DECXIN_VISUAL_LOOP_CONFIG max_yaw_rad=" << visualMaxYaw
                   << " scope=stereo_imu acceptance=visual correction=gravity_preserving min_projected_matches=80";
        cout << diagnostic.str() << endl;
    }
''')
    text = replace_once(text,
        '    if(mpLastMap->IsInertial() && !mpLastMap->GetIniertialBA2())',
        '''    const bool visualStereoLoops = DecxinVisualLoopsEnabled() && mpTracker->mSensor == System::IMU_STEREO;
    if(mpLastMap->IsInertial() && !mpLastMap->GetIniertialBA2() && !visualStereoLoops)''')
    # Bypassing the detection delay is loop-only: retain the former BA2
    # prerequisite for inertial map merging, which shares place recognition.
    text = replace_once(text,
        '                        (!mpCurrentKF->GetMap()->isImuInitialized()))',
        '''                        (!mpCurrentKF->GetMap()->isImuInitialized() ||
                         (visualLoops && mpTracker->mSensor == System::IMU_STEREO && !mpCurrentKF->GetMap()->GetIniertialBA2())))''')
    text = replace_once(text,
        '                    if(mpCurrentKF->GetMap()->IsInertial())\n                    {\n                        Sophus::SE3d Twc',
        '''                    if (visualLoops && mpTracker->mSensor == System::IMU_STEREO)
                    {
                        const Sophus::SE3d Twc = mpCurrentKF->GetPoseInverse().cast<double>();
                        const g2o::Sim3 worldFromCamera(Twc.unit_quaternion(), Twc.translation(), 1.0);
                        const g2o::Sim3 rawCorrection = worldFromCamera * mg2oLoopScw;
                        const bool gravityAligned = mpCurrentKF->GetMap()->isImuInitialized();
                        const Eigen::Vector3d phi = LogSO3(rawCorrection.rotation().toRotationMatrix());
                        const double yaw = decxin::visualLoopYaw(rawCorrection.rotation().toRotationMatrix(), gravityAligned);
                        const bool yawPass = decxin::acceptVisualLoopYaw(yaw, visualMaxYaw);
                        int projectedMatches = -1;
                        if (yawPass)
                        {
                            if (gravityAligned)
                            {
                                const Eigen::Isometry3d correction = decxin::gravityPreservingCorrection(
                                    yaw, Twc.translation(), mg2oLoopScw.inverse().translation());
                                const g2o::Sim3 projected(correction.linear(), correction.translation(), 1.0);
                                mg2oLoopScw = worldFromCamera.inverse() * projected;
                            }
                            // Verify the pose actually applied, using the existing visual
                            // projection settings and 80-match acceptance threshold.
                            ORBmatcher matcher(0.9, true);
                            Sophus::Sim3f candidate = Converter::toSophus(mg2oLoopScw);
                            vector<MapPoint*> matches(mpCurrentKF->GetMapPointMatches().size(), static_cast<MapPoint*>(NULL));
                            projectedMatches = matcher.SearchByProjection(mpCurrentKF, candidate, mvpLoopMPs, matches, 5, 1.0);
                            if (projectedMatches >= 80) mvpLoopMatchedMPs.swap(matches);
                        }
                        bGoodLoop = yawPass && projectedMatches >= 80;
                        std::ostringstream diagnostic;
                        diagnostic << std::setprecision(17) << "DECXIN_VISUAL_LOOP_GATE timestamp=" << mpCurrentKF->mTimeStamp
                                   << " current_kf=" << mpCurrentKF->mnId << " matched_kf=" << mpLoopMatchedKF->mnId
                                   << " phi_x_rad=" << phi(0) << " phi_y_rad=" << phi(1) << " phi_z_rad=" << phi(2)
                                   << " yaw_rad=" << yaw << " max_yaw_rad=" << visualMaxYaw
                                   << " yaw_axis=" << (gravityAligned ? "world_z" : "initial_camera_y")
                                   << " yaw_pass=" << yawPass << " projected_matches=" << projectedMatches
                                   << " imu_initialized=" << gravityAligned << " imu_ba2=" << mpCurrentKF->GetMap()->GetIniertialBA2()
                                   << " gate_pass=" << bGoodLoop;
                        cout << diagnostic.str() << endl;
                        if (!bGoodLoop) cout << "BAD LOOP!!!" << endl;
                    }
                    else if(mpCurrentKF->GetMap()->IsInertial())
                    {
                        Sophus::SE3d Twc''')
    return text


def build(root, output):
    native = root/'build'
    flags_file = native/'CMakeFiles/ORB_SLAM3.dir/flags.make'
    link_file = native/'CMakeFiles/ORB_SLAM3.dir/link.txt'
    original_library = root/'lib/libORB_SLAM3.so'
    source_file = root/'src/LoopClosing.cc'
    helper = WORKSPACE/'tools/decxin_visual_loop_policy.hpp'
    link = shlex.split(link_file.read_text())
    objects = [native/token for token in link if token.endswith('.o')]
    inputs = [source_file, original_library, flags_file, link_file, helper, Path(__file__),
              *objects, *sorted((root/'include').rglob('*.h'))]
    fingerprint = hashlib.sha256(json.dumps({str(p):digest(p) for p in inputs},sort_keys=True).encode()).hexdigest()
    library = output/'lib/libORB_SLAM3.so'
    manifest = output/'build.json'
    if library.is_file() and manifest.is_file():
        previous = json.loads(manifest.read_text())
        if previous.get('input_sha256') == fingerprint and previous.get('library_sha256') == digest(library):
            print(f'Visual loop library ready: {library}',flush=True)
            return
    original = source_file.read_text()
    proposed = patch(original)
    source = output/'LoopClosing.cc'
    source.write_text(proposed)
    (output/helper.name).write_bytes(helper.read_bytes())
    (output/'visual_loop.patch').write_text(''.join(difflib.unified_diff(original.splitlines(True),proposed.splitlines(True),
        fromfile='a/src/LoopClosing.cc',tofile='b/src/LoopClosing.cc')))
    flags = dict(re.findall(r'^(CXX_\w+) = (.*)$',flags_file.read_text(),re.M))
    with (output/'compile.log').open('w') as log:
        def relink(target, replacement=None):
            command = list(link)
            command[command.index('-o')+1] = str(target)
            if replacement is not None:
                command[command.index('CMakeFiles/ORB_SLAM3.dir/src/LoopClosing.cc.o')] = str(replacement)
            subprocess.run(command,cwd=native,stdout=log,stderr=subprocess.STDOUT,check=True)
        with tempfile.TemporaryDirectory(prefix='.build_',dir=output) as temporary:
            folder = Path(temporary)
            baseline = folder/'baseline.so'
            print('Verifying cached native objects against the original library ...',flush=True)
            relink(baseline)
            if digest(baseline) != digest(original_library):
                raise ValueError('Cached objects do not reproduce the original library; rebuild the original native core first')
            obj = folder/'LoopClosing.cc.o'
            command = [link[0]]
            for key in ('CXX_DEFINES','CXX_INCLUDES','CXX_FLAGS'):
                command.extend(shlex.split(flags[key]))
            command.extend(['-I'+str(output),'-c',str(source),'-o',str(obj)])
            print(f'Building visual loop mode; compiler output: {output/"compile.log"}',flush=True)
            subprocess.run(command,cwd=native,stdout=log,stderr=subprocess.STDOUT,check=True)
            candidate = folder/'libORB_SLAM3.so'
            relink(candidate,obj)
            library.parent.mkdir(parents=True,exist_ok=True)
            os.replace(candidate,library)
    manifest.write_text(json.dumps({'input_sha256':fingerprint,'library_sha256':digest(library),
        'original_library_sha256':digest(original_library),'original_root':str(root),
        'cached_objects_reproduce_original_library':True,'mode':'stereo_imu_visual_loops'},indent=2)+'\n')
    print(f'Visual loop library built: {library}',flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path(os.environ.get('ORB_SLAM3_ROOT','/home/gkk/ORB_SLAM3')))
    parser.add_argument('--output',type=Path,default=WORKSPACE/'build_decxin_visual_loop')
    args = parser.parse_args()
    output = args.output.expanduser().resolve()
    output.mkdir(parents=True,exist_ok=True)
    with (output/'.build.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        build(args.root.expanduser().resolve(),output)


if __name__ == '__main__':
    try:
        main()
    except (OSError,ValueError,subprocess.CalledProcessError) as error:
        print(f'Visual loop build failed: {error}',file=sys.stderr)
        sys.exit(1)
