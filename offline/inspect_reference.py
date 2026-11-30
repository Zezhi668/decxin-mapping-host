#!/usr/bin/env python3
"""Start/stop a persistent localhost-only Gaussian inspector owned by this installation."""
import argparse
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import urllib.request


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('reference', type=Path, nargs='?')
    p.add_argument('--port', type=int, default=8088)
    p.add_argument('--local-frame', type=Path)
    p.add_argument('--stop', action='store_true')
    p.add_argument('--backend', choices=('webgl', 'cuda'), default='cuda')
    a = p.parse_args()
    root = Path(__file__).resolve().parent
    if not 1024 <= a.port <= 65535:
        p.error('Port must be between 1024 and 65535')
    logs = root/'logs'
    logs.mkdir(exist_ok=True)
    record = logs/f'inspector-{a.port}.json'
    script = root/('view_cuda_reference.py' if a.backend == 'cuda' else 'view_reference.py')
    running = False
    if record.exists():
        previous = json.loads(record.read_text())
        try:
            command = Path(f'/proc/{previous["pid"]}/cmdline').read_bytes().split(b'\0')
            owned_scripts = [str(root/name).encode() for name in ('view_reference.py', 'view_cuda_reference.py')]
            running = (any(name in command for name in owned_scripts) and b'--host' in command
                       and b'127.0.0.1' in command and str(a.port).encode() in command)
        except FileNotFoundError:
            pass
    if a.stop:
        if running:
            os.kill(previous['pid'], signal.SIGTERM)
        record.unlink(missing_ok=True)
        print(json.dumps({'stopped': running, 'port': a.port}))
        return
    if running:
        raise ValueError('This inspector is already running; stop it before changing the reference')
    if a.reference is None:
        p.error('Reference directory is required')
    if a.backend == 'cuda' and a.local_frame:
        p.error('Use native coordinates for CUDA inspection; the WebGL inspector supports manual ENU display')
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind(('127.0.0.1', a.port))
    # Verify the reference before starting the persistent process.
    from view_reference import load_scene
    load_scene(a.reference.resolve(), a.local_frame)
    executable = root/'train-env/bin/python' if a.backend == 'cuda' else Path(sys.executable)
    command = [str(executable), str(script), str(a.reference.resolve()), '--host', '127.0.0.1', '--port', str(a.port)]
    if a.local_frame:
        command += ['--local-frame', str(a.local_frame.resolve())]
    log_path = logs/f'inspector-{a.port}.log'
    environment = os.environ.copy()
    if a.backend == 'cuda':
        environment.setdefault('CUDA_HOME', '/usr/local/cuda-11.8')
        environment['PATH'] = environment['CUDA_HOME']+'/bin:'+environment.get('PATH', '')
        environment.setdefault('TORCH_CUDA_ARCH_LIST', '8.6')
        environment.setdefault('MAX_JOBS', '2')
    with log_path.open('w') as log:
        process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log,
                                   stderr=subprocess.STDOUT, start_new_session=True, cwd=root, env=environment)
    ready = False
    for _ in range(60):
        if process.poll() is not None:
            raise RuntimeError('Inspector failed to start; see '+str(log_path))
        try:
            with urllib.request.urlopen(f'http://127.0.0.1:{a.port}/', timeout=.5) as response:
                if response.status == 200:
                    ready = True
                    break
        except OSError:
            time.sleep(.25)
    if not ready:
        process.terminate()
        raise RuntimeError('Inspector did not become ready; see '+str(log_path))
    state = {'pid': process.pid, 'reference': str(a.reference.resolve()),
             'url': f'http://127.0.0.1:{a.port}', 'bind': '127.0.0.1', 'log': str(log_path), 'backend': a.backend}
    record.write_text(json.dumps(state, indent=2)+'\n')
    print(json.dumps(state, indent=2))


if __name__ == '__main__':
    main()
