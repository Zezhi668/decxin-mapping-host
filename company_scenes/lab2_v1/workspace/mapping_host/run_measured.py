#!/usr/bin/env python3
"""Measure one mapper process, including TensorRT memory visible to NVML."""
import argparse
import json
from pathlib import Path
import subprocess
import time
p=argparse.ArgumentParser();p.add_argument('--report',type=Path,required=True);p.add_argument('--log',type=Path,required=True);p.add_argument('command',nargs=argparse.REMAINDER);a=p.parse_args()
command=a.command[1:] if a.command and a.command[0]=='--' else a.command
if not command:p.error('Missing command after --')
started=time.monotonic();peak_rss=peak_gpu=0;samples=0
with a.log.open('x') as log:
    process=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT)
    report={'pid':process.pid,'elapsed_s':0,'peak_rss_mib':0,'peak_gpu_mib':0,'samples':0,'sample_interval_s':1,'exit_code':None,'command':command}
    while process.poll() is None:
        try:
            status=Path('/proc')/str(process.pid)/'status'
            lines=status.read_text().splitlines()
            for line in lines:
                if line.startswith('VmHWM:'):peak_rss=max(peak_rss,int(line.split()[1]))
        except FileNotFoundError:pass
        try:
            result=subprocess.run(['nvidia-smi','--query-compute-apps=pid,used_gpu_memory','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=5,check=True)
            for row in result.stdout.splitlines():
                pid,memory=[v.strip() for v in row.split(',')]
                if int(pid)==process.pid:peak_gpu=max(peak_gpu,int(memory))
        except (subprocess.SubprocessError,ValueError):pass
        samples+=1
        report={'pid':process.pid,'elapsed_s':time.monotonic()-started,'peak_rss_mib':peak_rss/1024,'peak_gpu_mib':peak_gpu,'samples':samples,'sample_interval_s':1,'exit_code':process.poll(),'command':command}
        a.report.write_text(json.dumps(report,indent=2)+'\n')
        time.sleep(1)
    report['exit_code']=process.returncode;report['elapsed_s']=time.monotonic()-started
    a.report.write_text(json.dumps(report,indent=2)+'\n')
raise SystemExit(process.returncode if process.returncode>=0 else 128-process.returncode)
