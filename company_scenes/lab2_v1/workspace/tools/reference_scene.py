#!/usr/bin/env python3
"""Resolve an explicitly selected scene or verified onboard bundle; no scene detection."""
import argparse
import json
from pathlib import Path
import re
import os
import sys
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mapping_host.mission.routing import DEFAULT_OUTPUT_NAMESPACE, output_namespace, validate_service


def resolve_scene(selector, workspace, catalog):
    workspace, catalog = Path(workspace).resolve(), Path(catalog)
    entries = json.loads(catalog.read_text())['scenes']
    entry = entries.get(selector)
    path = Path(entry['bundle']) if entry else Path(selector).expanduser()
    # Catalog entries are workspace-relative; direct paths remain shell-relative.
    bundle = ((workspace/path) if entry and not path.is_absolute() else path).resolve()
    manifest = json.loads((bundle/'reference_bundle.json').read_text())
    installation = json.loads((bundle/'OnboardInstallation.json').read_text())
    if installation.get('bundle_id') != manifest['bundle_id']:
        raise ValueError('Onboard installation and selected atlas identities differ')
    if not installation.get('vocabulary_sha256_verified'):
        raise ValueError('Selected bundle has no verified vocabulary installation')
    for name in ('atlas/Map.osa', 'calibration/source.yaml'):
        if not (bundle/name).is_file():
            raise ValueError('Selected bundle is missing '+name)
    label = selector if entry else bundle.name
    label = re.sub('[^A-Za-z0-9_-]', '_', label)
    if '\n' in str(bundle):
        raise ValueError('Bundle paths cannot contain newlines')
    mission_port = (entry or {}).get('mission_port', 8091)
    if not isinstance(mission_port, int) or isinstance(mission_port, bool) or not 1024 <= mission_port <= 65535:
        raise ValueError('Mission port must be an integer from 1024 to 65535')
    namespace = output_namespace((entry or {}).get('output_namespace', DEFAULT_OUTPUT_NAMESPACE))
    return dict(scene=label, bundle=str(bundle), atlas_sha256=manifest['bundle_id'],
                reference_map_id=manifest['map_id'], reference_init_kf_id=manifest['init_kf_id'],
                mission_port=mission_port, output_namespace=namespace)


def check_mission(bundle, port, namespace):
    """Exit 3 only when no service is listening; never reuse an incompatible API."""
    bundle = Path(bundle)
    token = bundle/'mission/api_token'
    manifest = json.loads((bundle/'reference_bundle.json').read_text())
    identity = f"{manifest['bundle_id']}:{manifest['map_id']}:{manifest['init_kf_id']}"
    headers = {'Authorization': 'Bearer '+token.read_text().strip()} if token.exists() else {}
    try:
        request = Request(f'http://127.0.0.1:{port}/service', headers=headers)
        with urlopen(request, timeout=1) as response:
            info = json.load(response)
        validate_service(info, map_id=identity, namespace=namespace,
                         ros_domain_id=int(os.environ.get('ROS_DOMAIN_ID', '0')))
    except HTTPError as error:
        raise ValueError('The existing service rejected authentication or lacks live-bridge metadata; '
                         'restart that service explicitly with the selected scene settings') from error
    except URLError as error:
        if isinstance(error.reason, ConnectionRefusedError):
            return 3
        raise ValueError('Mission service check failed: '+str(error)) from error
    return 0


def main():
    workspace = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('selector', nargs='?')
    p.add_argument('--catalog', type=Path, default=workspace/'orb_slam3_si/config/reference_scenes.json')
    p.add_argument('--list', action='store_true')
    p.add_argument('--shell', action='store_true')
    p.add_argument('--check-mission', action='store_true', help='Verify an existing ROS mission bridge for selector')
    p.add_argument('--mission-port', type=int, help='Override the selected API port for --check-mission')
    p.add_argument('--output-namespace', type=output_namespace, help='Override ROS routing for --check-mission')
    a = p.parse_args()
    try:
        if a.list:
            for name, entry in json.loads(a.catalog.read_text())['scenes'].items():
                print(name+'\t'+entry['bundle'])
            return
        if not a.selector:
            p.error('Select a named scene or an onboard bundle path')
        resolved = resolve_scene(a.selector, workspace, a.catalog)
        if a.check_mission:
            raise SystemExit(check_mission(resolved['bundle'], a.mission_port or resolved['mission_port'],
                                           a.output_namespace or resolved['output_namespace']))
        if a.shell:
            for key in ('bundle', 'scene', 'reference_map_id', 'mission_port', 'output_namespace'):
                print(resolved[key])
        else:
            print(json.dumps(resolved, indent=2))
    except (OSError, KeyError, ValueError) as error:
        p.exit(1, 'Scene selection failed: '+str(error)+'\n')


if __name__ == '__main__':
    main()
