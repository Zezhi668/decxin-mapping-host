"""Offline browser viewer and local mission services; no CUDA or SSH required."""
import argparse
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from urllib.parse import parse_qs, urlsplit
from urllib.request import Request, urlopen

from . import demo_control as control
from .import_demo_route import install
from .routing import validate_service
from .scenes import dense_to_reference, validate_scene

ROOT = control.ROOT
WEB = ROOT / 'mapping_host/web'


def bundle(scene):
    return control.bundle(scene)


def mission_request(scene, endpoint):
    entry = control.SCENES[scene]
    token = (bundle(scene) / 'mission/api_token').read_text().strip()
    req = Request(f"http://127.0.0.1:{entry['mission_port']}/{endpoint}",
                  headers={'Authorization': 'Bearer ' + token})
    with urlopen(req, timeout=3) as response:
        result = json.load(response)
    m = json.loads((bundle(scene) / 'reference_bundle.json').read_text())
    if result.get('map_id') != f"{m['bundle_id']}:{m['map_id']}:{m['init_kf_id']}":
        raise ValueError('Mission service map identity mismatch')
    return result


def scene_info(scene, live_only=False):
    b = bundle(scene)
    manifest = json.loads((b / 'reference_bundle.json').read_text())
    route = json.loads((b / 'trajectories/demo/route.json').read_text())
    state = mission_request(scene, 'state')
    return dict(scene=scene, manifest=manifest, route=route,
                T_enu_native=state['local_frame']['T_local_native_map'],
                dense_to_reference=dense_to_reference(b, manifest),
                map_url=f"/assets/{scene}/gaussian/point_cloud.ply?v={manifest['artifacts']['gaussian/point_cloud.ply']['sha256']}",
                renderer='browser WebGL2; no RTX connection',
                geographic_ground_truth=False, vehicle_commands_enabled=False, live_only=live_only)


def viewer_scenes(live_only=False, scene=None):
    if scene is not None:
        bundle(scene)
        selected = {scene: control.SCENES[scene]}
    else:
        selected = dict(control.SCENES)
    if not live_only:
        selected = {name: entry for name, entry in selected.items() if not entry.get('live_only', False)}
    if not selected:
        raise ValueError('No replay scenes selected; use --live for a live-only scene')
    return selected


def live_state(state):
    """A live viewer never substitutes a saved replay pose for lost localization."""
    result = dict(state)
    demo = result.pop('demo', None)
    pose = result.get('pose')
    age = pose.get('receive_age_s') if isinstance(pose, dict) else None
    valid = (result.get('localization_valid') is True and isinstance(age, (int, float))
             and not isinstance(age, bool) and math.isfinite(age) and 0 <= age <= 1.)
    if demo and (demo.get('running') or pose and pose.get('stamp_ns', 0) <= demo.get('pose_source_stamp_ns', 0)):
        valid = False
    if not valid:
        result['localization_valid'] = False
        result['pose'] = None
    return result


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(WEB), **kwargs)

    def log_message(self, *_):
        pass

    @property
    def live_only(self):
        return getattr(getattr(self, 'server', None), 'live_only', False)

    @property
    def scenes(self):
        return getattr(getattr(self, 'server', None), 'scenes', control.SCENES)

    def end_headers(self):
        self.send_header('X-Content-Type-Options', 'nosniff')
        super().end_headers()

    def reply(self, code, value):
        body = json.dumps(value, allow_nan=False).encode()
        self.send_response(code)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def translate_path(self, path):
        # Only the Gaussian artifact is public. Mission credentials, atlas,
        # recordings and unrelated workspace files are never HTTP assets.
        parts = urlsplit(path).path.strip('/').split('/')
        if len(parts) == 4 and parts[0] == 'assets' and parts[1] in self.scenes and parts[2:] == ['gaussian', 'point_cloud.ply']:
            return str(bundle(parts[1]) / 'gaussian/point_cloud.ply')
        if parts and parts[0] == 'assets':
            return str(WEB / '__missing__')
        return super().translate_path(path)

    def do_GET(self):
        parsed = urlsplit(self.path)
        if not parsed.path.startswith('/api/'):
            return super().do_GET()
        try:
            if parsed.path == '/api/health':
                return self.reply(200, dict(ready=True, rtx_required=False,
                    vehicle_commands_enabled=False, live_only=self.live_only,
                    demo=dict(stage='live') if self.live_only else control.status()))
            if parsed.path == '/api/scenes':
                return self.reply(200, dict(scenes=[dict(id=name, label=entry['label'])
                                                  for name,entry in self.scenes.items()], live_only=self.live_only))
            scene = parse_qs(parsed.query).get('scene', [next(iter(self.scenes))])[0]
            if scene not in self.scenes:
                raise ValueError('Scene is not enabled in this viewer')
            bundle(scene)  # strict scene whitelist
            if parsed.path == '/api/scene':
                return self.reply(200, scene_info(scene, self.live_only))
            if parsed.path == '/api/state':
                if self.live_only and control.worker_running():
                    raise ValueError('Recorded playback is active; stop it before live visualization')
                state = mission_request(scene, 'state')
                return self.reply(200, dict(mission=live_state(state) if self.live_only else state,
                    worker=dict(stage='live', failure=None) if self.live_only else control.status()))
            self.reply(404, dict(error='Unknown endpoint'))
        except (OSError, ValueError, KeyError) as error:
            self.reply(503, dict(error=str(error)))

    def do_POST(self):
        if self.live_only:
            return self.reply(403, dict(error='Recorded replay controls are disabled in the live viewer'))
        # Browsers must post JSON from this origin; no cross-origin controls.
        origin = self.headers.get('Origin')
        if (origin and urlsplit(origin).netloc != self.headers.get('Host')) or self.headers.get_content_type() != 'application/json':
            return self.reply(403, dict(error='Use this viewer to control playback'))
        try:
            if self.path != '/api/demo':
                return self.reply(404, dict(error='Unknown endpoint'))
            length = int(self.headers.get('Content-Length', '0'))
            if not 0 < length <= 1024:
                raise ValueError('Invalid command size')
            body = json.loads(self.rfile.read(length))
            self.reply(200, control.submit(body['scene']))
        except (ValueError, TypeError, KeyError) as error:
            self.reply(400, dict(error=str(error)))


def prepare_services(children, scenes=None, live_only=False):
    for scene, entry in (scenes if scenes is not None else control.SCENES).items():
        b = bundle(scene)
        m = validate_scene(entry, ROOT, Path.home()/'ORB_SLAM3/Vocabulary/ORBvoc.txt',
                           require_recording=not live_only)['manifest']
        try:
            service = mission_request(scene, 'service')
        except (OSError, ValueError):
            directory = ROOT / 'output/portable'; directory.mkdir(parents=True, exist_ok=True)
            with (directory / f'{scene}-mission.log').open('ab') as log:
                child = subprocess.Popen([sys.executable, '-m', 'mapping_host.mission.onboard',
                    str(b), '--port', str(entry['mission_port']), '--output-namespace',
                    entry['output_namespace']], cwd=ROOT, stdout=log,
                    stderr=subprocess.STDOUT, start_new_session=True)
            children.append(child)
            deadline = time.monotonic() + 60
            while True:
                try:
                    service = mission_request(scene, 'service')
                    if service.get('ros_bridge'): break
                except (OSError, ValueError): pass
                if child.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError(f'{scene} mission failed; see output/portable/{scene}-mission.log')
                time.sleep(.2)
        validate_service(service,map_id=f"{m['bundle_id']}:{m['map_id']}:{m['init_kf_id']}",
            namespace=entry['output_namespace'],
            ros_domain_id=int(os.environ.get('ROS_DOMAIN_ID','0')))
        current = mission_request(scene, 'state')
        route = json.loads((b / 'trajectories/demo/route.json').read_text())
        if not current['local_frame'] or len(current['waypoints']) != len(route['waypoints']):
            install(b / 'trajectories/demo', b, entry['mission_port'])
        print(json.dumps(dict(scene=scene, mission_ready=True, gaussians=m['gaussians'])), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bind', default='0.0.0.0')
    p.add_argument('--port', type=int, default=8080)
    p.add_argument('--live', action='store_true', help='Display fresh live reference poses, without replay controls')
    p.add_argument('--scene', help='Serve only this registered scene')
    p.add_argument('--check', action='store_true', help='Verify scene assets without starting services or opening hardware')
    a = p.parse_args()
    if not 1024 <= a.port <= 65535:
        p.error('--port must be from 1024 to 65535')
    selected = viewer_scenes(a.live, a.scene)
    if a.check:
        for name, entry in selected.items():
            checked = validate_scene(entry, ROOT, Path.home()/'ORB_SLAM3/Vocabulary/ORBvoc.txt',
                                     require_recording=not a.live)
            print(json.dumps(dict(scene=name, passed=True, live_only=a.live,
                                  gaussians=checked['model']['gaussians'])), flush=True)
        return
    if a.live and control.worker_running():
        raise ValueError('Stop recorded playback before starting the live viewer')
    children = []; server = None
    def stop(*_): raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, stop)
    try:
        prepare_services(children, selected, a.live)
        server = ThreadingHTTPServer((a.bind, a.port), Handler)
        server.live_only, server.scenes = a.live, selected
        print(f"{'Live viewer' if a.live else 'Offline demo'}: http://127.0.0.1:{a.port} (or http://<OPi-IP>:{a.port} through the company link)", flush=True)
        server.serve_forever(poll_interval=.3)
    except KeyboardInterrupt:
        pass
    finally:
        if server: server.server_close()
        # On container exit stop its own recorded demo before the ROS bridges.
        if not a.live and children and control.worker_running():
            control.submit('stop')
            deadline = time.monotonic() + 180
            while control.worker_running() and time.monotonic() < deadline: time.sleep(.2)
        for child in children:
            if child.poll() is None: child.send_signal(signal.SIGINT)
        for child in children: child.wait(timeout=20)


if __name__ == '__main__':
    main()
