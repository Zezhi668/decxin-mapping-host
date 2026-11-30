#!/usr/bin/env python3
"""Confirm a new Pangolin window opens and SIGINT stops the native node."""
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import time

workspace = Path(__file__).resolve().parents[1]
log_path = workspace / 'tests/results/viewer_smoke.log'
env = os.environ.copy()
env.update(ROS_DOMAIN_ID='89', ROS_LOCALHOST_ONLY='1', RMW_IMPLEMENTATION='rmw_fastrtps_cpp')


def viewer_windows():
    tree = subprocess.run(['xwininfo', '-root', '-tree'], env=env,
                          capture_output=True, text=True, timeout=5)
    if tree.returncode:
        raise RuntimeError('Cannot access desktop display: ' + tree.stderr.strip())
    return {line.strip().split()[0] for line in tree.stdout.splitlines()
            if '"ORB-SLAM3: Map Viewer"' in line}


before = viewer_windows()
with tempfile.TemporaryDirectory(prefix='decxin_viewer_') as output:
    env['ROS_LOG_DIR'] = output + '/ros_logs'
    command = [str(workspace / 'install_decxin/orbslam3_decxin/lib/orbslam3_decxin/orbslam3_decxin_node'),
               str(Path.home() / 'ORB_SLAM3/Vocabulary/ORBvoc.txt'),
               str(workspace / 'src/orbslam3_decxin/config/decxin_slam.yaml'),
               '--ros-args', '-p', 'use_viewer:=true', '-p', 'trajectory_dir:=' + output]
    process = None
    try:
        with log_path.open('w') as log:
            process = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT)
            deadline = time.monotonic() + 40
            while True:
                if process.poll() is not None:
                    raise RuntimeError('Viewer startup failed:\n' + log_path.read_text())
                new = viewer_windows() - before
                if new and 'Ready: orbslam3_decxin' in log_path.read_text():
                    print('PASS: ORB-SLAM3: Map Viewer opened on ' + env.get('DISPLAY', ''), flush=True)
                    break
                if time.monotonic() > deadline:
                    raise RuntimeError('Viewer window did not appear:\n' + log_path.read_text())
                time.sleep(0.2)
            process.send_signal(signal.SIGINT)
            status = process.wait(timeout=15)
        if status != 0:
            raise RuntimeError(f'Viewer shutdown exited {status}:\n' + log_path.read_text())
        print('PASS: viewer-enabled SIGINT shutdown; log: ' + str(log_path))
    finally:
        if process and process.poll() is None:
            process.send_signal(signal.SIGINT)
            try: process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill(); process.wait()
