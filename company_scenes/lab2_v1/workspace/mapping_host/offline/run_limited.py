#!/usr/bin/env python3
"""Measure one isolated process and stop it if the mapping resource budget is exceeded."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import time


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--report', type=Path, required=True)
    p.add_argument('--log', type=Path, required=True)
    p.add_argument('--max-gpu-mib', type=int, default=20000)
    p.add_argument('--max-rss-mib', type=int, default=16000)
    p.add_argument('command', nargs=argparse.REMAINDER)
    a = p.parse_args()
    command = a.command[1:] if a.command and a.command[0] == '--' else a.command
    if not command:
        p.error('Missing command')
    a.log.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    report = {'command': command, 'peak_rss_mib': 0, 'peak_gpu_mib': 0,
              'exit_code': None, 'budget_exceeded': None}
    with a.log.open('x') as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        report['pid'] = process.pid
        while process.poll() is None:
            try:
                for line in Path(f'/proc/{process.pid}/status').read_text().splitlines():
                    if line.startswith('VmHWM:'):
                        report['peak_rss_mib'] = max(report['peak_rss_mib'], int(line.split()[1])/1024)
            except FileNotFoundError:
                pass
            try:
                query = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,used_gpu_memory',
                                        '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=5, check=True)
                for row in query.stdout.splitlines():
                    pid, memory = row.split(',')
                    if int(pid) == process.pid:
                        report['peak_gpu_mib'] = max(report['peak_gpu_mib'], int(memory))
            except (ValueError, subprocess.SubprocessError):
                pass
            for field, maximum in [('peak_gpu_mib', a.max_gpu_mib), ('peak_rss_mib', a.max_rss_mib)]:
                if report[field] > maximum:
                    report['budget_exceeded'] = field
                    if process.poll() is not None:
                        break
                    os.killpg(process.pid, signal.SIGTERM)
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                    break
            report['elapsed_s'] = time.monotonic()-started
            a.report.write_text(json.dumps(report, indent=2)+'\n')
            time.sleep(1)
        report['exit_code'] = process.returncode
        report['elapsed_s'] = time.monotonic()-started
        a.report.write_text(json.dumps(report, indent=2)+'\n')
    raise SystemExit(3 if report['budget_exceeded'] else (process.returncode if process.returncode >= 0 else 128-process.returncode))


if __name__ == '__main__':
    main()
