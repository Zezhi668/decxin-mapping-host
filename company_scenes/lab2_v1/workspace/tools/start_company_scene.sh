#!/usr/bin/env bash
# One live SI/UART session plus the reference-pose bridge for a returned scene.
set -eo pipefail
workspace="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec python3 - "$workspace" "$@" <<'PY'
"""Supervise only processes owned by this launcher; never stop another session."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
import uuid


def arguments(argv):
    parser = argparse.ArgumentParser(prog='start_company_scene.sh',
        description='Live stereo+IMU SI, sparse-frame UART and dense-scene reference pose.',
        epilog='Example: tools/start_company_scene.sh lobby --calibration-profile decxin_01 serial_device:=/dev/ttyS3\n'
               'Run tools/start_company_viewer.sh --scene lobby separately for the dense viewer.\n'
               'Ctrl+C stops this session and allows 60 seconds for SLAM map exports.\n'
               'Existing telemetry configuration, including company test fields, is preserved.',
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('scene', nargs='?', help='Scene ID from maps/demo_scenes.json')
    parser.add_argument('--list', action='store_true', help='List registered scene IDs without starting anything')
    parser.add_argument('--check', action='store_true', help='Validate assets, calibration and installed launch dependencies; open no camera/UART/service')
    parser.add_argument('--calibration-profile', default=os.environ.get('DECXIN_CALIBRATION_PROFILE'),
                        help='Physical camera: decxin_01, decxin_02 or decxin_03 (or DECXIN_CALIBRATION_PROFILE)')
    parser.add_argument('--max-fps', type=float, help='SLAM image rate, 1–60 Hz; defaults to scene setting')
    parser.add_argument('--reference-hz', type=float, default=2., help='Frozen-reference PnP rate, default 2 Hz')
    args, extra = parser.parse_known_args(argv)
    if args.list:
        if args.scene or extra:
            parser.error('--list does not accept a scene or launch overrides')
        return args, []
    if not args.scene:
        parser.error('Select a registered scene, or use --list')
    if args.calibration_profile not in ('decxin_01', 'decxin_02', 'decxin_03'):
        parser.error('Select the attached physical rig with --calibration-profile decxin_01, decxin_02 or decxin_03')
    fixed = {'settings', 'reference_map', 'reference_map_id', 'reference_pose_method', 'tracking_mode',
             'output_directory', 'use_sim_time', 'max_fps', 'reference_localization_hz',
             'publish_robot_state', 'publish_legacy_topics', 'vocabulary'}
    for value in extra:
        if not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*:=.+', value, flags=re.DOTALL):
            parser.error('Additional arguments must be ROS launch overrides name:=value: '+value)
        if value.split(':=', 1)[0] in fixed:
            parser.error('The scene launcher owns this argument: '+value.split(':=', 1)[0])
    for name, value in (('--max-fps', args.max_fps), ('--reference-hz', args.reference_hz)):
        if value is not None and (not math.isfinite(value) or not 0 < value <= 60):
            parser.error(name+' must be positive, finite and at most 60')
    if args.max_fps is not None and args.max_fps < 1:
        parser.error('--max-fps must be at least 1')
    return args, extra


def make_plan(root, args, extra):
    from mapping_host.mission.scenes import catalog_path, load_catalog, validate_scene
    entries = load_catalog(catalog_path(root), root)
    if args.list:
        return dict(scenes={name: dict(label=e['label'], bundle=e['bundle']) for name, e in entries.items()})
    if args.scene not in entries:
        raise ValueError('Unknown scene '+args.scene+'; use --list')
    vocabulary = Path.home()/'ORB_SLAM3/Vocabulary/ORBvoc.txt'
    entry = entries[args.scene]
    checked = validate_scene(entry, root, vocabulary, require_recording=False)
    bundle = Path(checked['bundle'])
    manifest = checked['manifest']
    if (not isinstance(manifest['map_id'], int) or isinstance(manifest['map_id'], bool) or manifest['map_id'] < 0
            or not isinstance(manifest['init_kf_id'], int) or isinstance(manifest['init_kf_id'], bool)
            or manifest['init_kf_id'] < 0):
        raise ValueError('The reference bundle must identify one nonnegative map and initial keyframe')
    # The reference creator's calibration remains an artifact; the live rig uses
    # its own verified physical-camera profile through the main SI launcher.
    rate = args.max_fps if args.max_fps is not None else entry['max_fps']
    if not 1 <= rate <= 60:
        raise ValueError('Scene max_fps must be from 1 to 60')
    label = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid.uuid4().hex[:8]
    output = root/'output/company_live'/(args.scene+'_'+label)
    command = [str(root/'start_orb_slam3_si.sh'), '--calibration-profile', args.calibration_profile,
        'tracking_mode:=stereo_inertial', 'reference_pose_method:=pnp',
        'reference_map:='+str(bundle/'atlas/Map.osa'), 'reference_map_id:='+str(manifest['map_id']),
        'output_directory:='+str(output), 'max_fps:='+str(rate),
        'reference_localization_hz:='+str(args.reference_hz), 'use_sim_time:=false',
        'publish_robot_state:=true', 'publish_legacy_topics:=true',
        'visualize:=false', 'use_viewer:=false', *extra]
    return dict(scene=args.scene, bundle=str(bundle), atlas_sha256=manifest['bundle_id'],
        reference_map_id=manifest['map_id'], reference_init_kf_id=manifest['init_kf_id'],
        calibration_profile=args.calibration_profile, mission_port=entry['mission_port'],
        output_namespace=entry['output_namespace'], output=str(output), slam_command=command,
        navigation_frame='current local sparse SI map', visualization_frame=manifest['native_frame'],
        uart_configuration='existing SI telemetry and UART configuration, unchanged',
        recorded_replay_started=False)


def ros_command(root, command):
    # Pass every path/argument as an argv entry, never interpolate shell code.
    return ['/bin/bash', '-c',
        'set -e; source /opt/ros/humble/setup.bash; source "$1/install_uav_bridge/local_setup.bash"; '
        'source "$1/orb_slam3_si/install/local_setup.bash"; shift; exec "$@"',
        'company-scene-ros', str(root), *command]


def stop_owned(child, grace=20.):
    if child is None or child.poll() is not None:
        return
    for signum, timeout in ((signal.SIGINT, grace), (signal.SIGTERM, 5.), (signal.SIGKILL, 5.)):
        try:
            os.killpg(child.pid, signum)
        except ProcessLookupError:
            return
        try:
            child.wait(timeout=timeout)
            return
        except subprocess.TimeoutExpired:
            pass


def conflicting_processes():
    found = []
    executables = {'decxin_driver', 'orb_slam3_si_node', 'robot_state_serial_node.py'}
    modules = {'mapping_host.mission.run_demo'}
    for process in Path('/proc').glob('[0-9]*'):
        try:
            argv = [os.fsdecode(a) for a in (process/'cmdline').read_bytes().split(b'\0') if a]
        except OSError:
            continue
        bag_play = any(Path(a).name == 'ros2' and argv[i+1:i+3] == ['bag', 'play']
                       for i, a in enumerate(argv))
        if any(Path(a).name in executables for a in argv[:2]) or modules.intersection(argv) or bag_play:
            found.append(dict(pid=int(process.name), command=argv[:4]))
    return found


def run_live(root, plan, env):
    from tools.reference_scene import check_mission
    directory = root/'output/company_live'
    directory.mkdir(parents=True, exist_ok=True)
    bridge = slam = None
    with (directory/'.session.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError('Another company scene session is running; stop it before selecting a new scene')
        conflicts = conflicting_processes()
        if conflicts:
            raise ValueError('Stop existing camera/SI/UART or recorded replay processes first: '+json.dumps(conflicts))
        # Reject an incompatible API instead of replacing another person's bridge.
        existing = check_mission(plan['bundle'], plan['mission_port'], plan['output_namespace'])
        output = Path(plan['output']); output.mkdir(parents=True)
        (output/'LiveSceneSession.json').write_text(json.dumps(plan, indent=2)+'\n')
        with (output/'mission.log').open('ab') as bridge_log:
            try:
                if existing == 3:
                    bridge = subprocess.Popen(ros_command(root, [sys.executable, '-m',
                        'mapping_host.mission.onboard', plan['bundle'], '--port', str(plan['mission_port']),
                        '--output-namespace', plan['output_namespace']]), cwd=root, env=env,
                        stdout=bridge_log, stderr=subprocess.STDOUT, start_new_session=True)
                    deadline = time.monotonic()+30
                    while True:
                        if bridge.poll() is not None:
                            raise ValueError('Reference bridge exited; inspect '+str(output/'mission.log'))
                        try:
                            if check_mission(plan['bundle'], plan['mission_port'], plan['output_namespace']) == 0:
                                break
                        except ValueError:
                            # A just-started API briefly reports ros_bridge=false.
                            pass
                        if time.monotonic() >= deadline:
                            raise ValueError('Reference bridge did not become ready; inspect '+str(output/'mission.log'))
                        time.sleep(.25)
                else:
                    print('Using the existing compatible reference bridge; it will remain running.', flush=True)
                slam = subprocess.Popen(plan['slam_command'], cwd=root, env=env, start_new_session=True)
                last_probe = time.monotonic()
                while slam.poll() is None:
                    if bridge is not None and bridge.poll() is not None:
                        raise ValueError('Owned reference bridge exited; stopping this live SI/UART session')
                    if time.monotonic()-last_probe >= 1.:
                        if check_mission(plan['bundle'], plan['mission_port'], plan['output_namespace']) != 0:
                            raise ValueError('Reference bridge became unavailable; stopping this live SI/UART session')
                        last_probe = time.monotonic()
                    time.sleep(.25)
                return slam.returncode
            finally:
                # ROS launch gets its configured export grace before termination.
                stop_owned(slam, grace=70.)
                stop_owned(bridge)


def main(root, argv):
    sys.path.insert(0, str(root))
    args, extra = arguments(argv)
    plan = make_plan(root, args, extra)
    print(json.dumps(plan, indent=2), flush=True)
    if args.list:
        return 0
    domain = int(os.environ.get('ROS_DOMAIN_ID', '0'))
    if not 0 <= domain <= 232:
        raise ValueError('ROS_DOMAIN_ID must be from 0 to 232 on this Linux host')
    env = dict(os.environ, ROS_DOMAIN_ID=str(domain), ROS_LOCALHOST_ONLY='1',
               RMW_IMPLEMENTATION=os.environ.get('RMW_IMPLEMENTATION', 'rmw_fastrtps_cpp'),
               OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='2')
    # Preflight imports and installed binaries before creating a service/device.
    subprocess.run(ros_command(root, [sys.executable, '-c',
        'import rclpy; from geometry_msgs.msg import PoseStamped; from std_msgs.msg import String; '
        'from mapping_host.mission.onboard import main']), cwd=root, env=env, check=True)
    checked = subprocess.run([*plan['slam_command'], '--check'], cwd=root, env=env)
    if checked.returncode or args.check:
        return checked.returncode
    def interrupt(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGINT, interrupt)
    return run_live(root, plan, env)


if __name__ == '__main__':
    try:
        sys.exit(main(Path(sys.argv[1]).resolve(), sys.argv[2:]))
    except KeyboardInterrupt:
        sys.exit(130)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        sys.exit('Company scene launch failed: '+str(error))
PY
