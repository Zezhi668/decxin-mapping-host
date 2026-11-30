"""One serialized, restartable scene switch for recorded dense-map demos."""
import fcntl
import json
import os
import shlex
from pathlib import Path
import subprocess
import time
import uuid
from .scenes import load_catalog, relative_file

ROOT=Path(__file__).resolve().parents[2]
DIRECTORY=ROOT/'output/dense_demo'
SCENES=load_catalog(root=ROOT)


def bundle(scene):
    if scene not in SCENES:
        raise ValueError('Choose a registered scene: ' + ', '.join(SCENES))
    return relative_file(ROOT, SCENES[scene]['bundle'])


def atomic_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+f'.{os.getpid()}.tmp')
    temp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');temp.replace(path)


def worker_running():
    path=DIRECTORY/'.worker.lock'
    if not path.exists():return False
    with path.open('r') as f:
        try:fcntl.flock(f,fcntl.LOCK_SH|fcntl.LOCK_NB)
        except BlockingIOError:return True
    return False


def submit(scene):
    if scene not in (*SCENES,'both','all','stop'):raise ValueError('Choose a registered scene, all or stop')
    if scene in SCENES and SCENES[scene].get('live_only', False):
        raise ValueError('This scene is live-only; start the live viewer and camera localization')
    if scene in ('both', 'all') and not any(not entry.get('live_only', False) for entry in SCENES.values()):
        raise ValueError('No recorded scenes are registered; start the live viewer')
    DIRECTORY.mkdir(parents=True,exist_ok=True)
    with (DIRECTORY/'.submit.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        request=dict(id=uuid.uuid4().hex,scene=scene,requested_at=time.time())
        atomic_json(DIRECTORY/'request.json',request)
        if scene!='stop' and not worker_running():
            # Worker itself takes an exclusive lock before importing ROS.
            shell='source /opt/ros/humble/setup.bash\nsource '+shlex.quote(str(ROOT/'orb_slam3_si/install/local_setup.bash'))+'\nexec python3 -m mapping_host.mission.run_demo --worker'
            with (DIRECTORY/'worker.log').open('ab') as log:
                process=subprocess.Popen(['/bin/bash','-c',shell],cwd=ROOT,stdin=subprocess.DEVNULL,
                    stdout=log,stderr=subprocess.STDOUT,start_new_session=True,
                    env=dict(os.environ,ROS_DOMAIN_ID='0',ROS_LOCALHOST_ONLY='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='2'))
            request['worker_pid']=process.pid
        return request


def status():
    path=DIRECTORY/'status.json'
    result=json.loads(path.read_text()) if path.exists() else dict(stage='not_started')
    result['worker_running']=worker_running()
    return result
