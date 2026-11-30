#!/usr/bin/env python3
"""Load a verified recorded route into the shared mission, leaving it paused."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request,urlopen

import numpy as np


def install(route_directory, bundle, port):
    directory,bundle=Path(route_directory).resolve(),Path(bundle).resolve()
    route=json.loads((directory/'route.json').read_text())
    proof=json.loads((directory/'RouteManifest.json').read_text())
    manifest=json.loads((bundle/'reference_bundle.json').read_text())
    if (route['atlas_sha256']!=manifest['bundle_id'] or proof['atlas_sha256']!=manifest['bundle_id']
            or route['dense_ply_sha256']!=manifest['artifacts']['gaussian/point_cloud.ply']['sha256']):
        raise ValueError('Route and selected dense/reference map differ')
    for name,digest in proof['artifacts'].items():
        path=Path(name)
        if path.is_absolute() or '..' in path.parts or hashlib.sha256((directory/path).read_bytes()).hexdigest()!=digest:
            raise ValueError('Route artifact changed: '+name)
    token=(bundle/'mission/api_token').read_text().strip()
    def request(path,body=None):
        req=Request(f'http://127.0.0.1:{port}'+path,data=json.dumps(body).encode() if body is not None else None,
            headers={'Authorization':'Bearer '+token,'Content-Type':'application/json'})
        try:
            with urlopen(req,timeout=3) as response:return json.load(response)
        except HTTPError as error:
            raise ValueError(json.load(error).get('error',str(error))) from error
    identity=f"{manifest['bundle_id']}:{manifest['map_id']}:{manifest['init_kf_id']}"
    def command(op,**values):
        current=request('/state')
        if current['map_id']!=identity:raise ValueError('API belongs to another map')
        return request('/command',dict(operation=op,map_id=identity,revision=current['revision'],**values))
    state=request('/state')
    if state['map_id']!=identity or state['active']:raise ValueError('Require matching inactive mission')
    if not state['local_frame']:
        frame=route['suggested_local_frame']
        state=command('set_frame',**{k:frame[k] for k in ('origin_native_m','north_point_native_m','up_native')})
    R=np.array(state['local_frame']['T_local_native_map'])[:3,:3]
    expected=[]
    for item in route['waypoints']:
        f=R@np.array(item['camera_forward_native'])
        if np.linalg.norm(f[:2])<.1:raise ValueError('Camera heading is vertical in selected local frame')
        expected.append(dict(position_native_m=item['position_native_m'],
            heading_deg_north=math.degrees(math.atan2(f[0],f[1])),
            yaw_enu_rad=math.atan2(f[1],f[0]),acceptance_radius_m=item['acceptance_radius_m']))
    if len(state['waypoints'])>len(expected):raise ValueError('Existing mission is not this route; it was left unchanged')
    for old,new in zip(state['waypoints'],expected):
        if (not np.allclose(old['position_native_m'],new['position_native_m'],atol=1e-8,rtol=0)
                or abs(math.remainder(old['yaw_enu_rad']-new['yaw_enu_rad'],2*math.pi))>1e-8
                or old['acceptance_radius_m']!=new['acceptance_radius_m']):
            raise ValueError('Existing mission is not a prefix of this route; it was left unchanged')
    # An interrupted import can resume only from an exact matching prefix.
    for item in expected[len(state['waypoints']):]:
        state=command('add_waypoint',**{k:v for k,v in item.items() if k!='yaw_enu_rad'})
    state=command('pause')
    assert not state['active'] and len(state['waypoints'])==len(expected)
    result=dict(scene=route['scene'],map_id=identity,waypoints=len(expected),mission_revision=state['revision'],
        active=False,next_waypoint=state['next_index'],local_frame=state['local_frame'],
        route_sha256=hashlib.sha256((directory/'route.json').read_bytes()).hexdigest(),vehicle_commands_sent=False)
    (directory/'MissionInstallation.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ('scene','waypoints','active','mission_revision','next_waypoint')},indent=2))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('route',type=Path);p.add_argument('--bundle',type=Path,required=True);p.add_argument('--port',type=int,required=True)
    a=p.parse_args();install(a.route,a.bundle,a.port)
