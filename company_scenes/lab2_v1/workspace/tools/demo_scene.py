#!/usr/bin/env python3
"""Check/register a new 3DGS reference scene without rewriting the viewer."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mapping_host.mission.scenes import ROOT, catalog_path, load_catalog, validate_scene


def ensure_stopped():
    services = {'mapping_host.mission.portable', 'mapping_host.mission.run_demo', 'mapping_host.mission.onboard'}
    for process in Path('/proc').glob('[0-9]*'):
        try:
            args = (process/'cmdline').read_bytes().split(b'\0')
        except OSError:
            continue
        if services.intersection(os.fsdecode(a) for a in args):
            raise ValueError('Stop the portable viewer, recorded replay and mission services before changing the catalog')


def register(root, catalog, scene, entry, *, replace=False, vocabulary=None):
    root, catalog = Path(root).resolve(), Path(catalog).resolve()
    catalog.parent.mkdir(parents=True, exist_ok=True)
    with catalog.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        ensure_stopped()
        current = json.loads(catalog.read_text())
        if scene in current['scenes'] and not replace:
            raise ValueError('Scene already exists; use --replace to select a new version for this slot')
        updated = dict(current, scenes=dict(current['scenes'], **{scene: entry}))
        descriptor, filename = tempfile.mkstemp(prefix='.scene-catalog-', suffix='.json', dir=catalog.parent)
        os.close(descriptor); temporary = Path(filename)
        try:
            temporary.write_text(json.dumps(updated, indent=2, allow_nan=False)+'\n')
            entries = load_catalog(temporary, root)
            checked = validate_scene(entries[scene], root, vocabulary,
                                     require_recording=not entries[scene].get('live_only', False))
            ensure_stopped()
            # Make the full local installation usable by the saved-reference launcher too.
            marker = Path(checked['bundle'])/'OnboardInstallation.json'
            if marker.exists():
                saved = json.loads(marker.read_text())
                if saved['bundle_id'] != checked['manifest']['bundle_id']:
                    raise ValueError('Existing installation metadata belongs to another atlas; use a new bundle directory')
            else:
                if vocabulary is None:
                    raise ValueError('A new onboard installation needs --vocabulary verification')
                marker.write_text(json.dumps(dict(bundle_id=checked['manifest']['bundle_id'],
                    vocabulary_sha256_verified=True, verified_artifacts=list(checked['manifest']['artifacts']),
                    dense_model_location='local', local_frame_assigned=False,
                    runtime_started=False, live_localization_validated=False), indent=2)+'\n')
            label = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid.uuid4().hex[:8]
            backup = catalog.with_name(catalog.stem+'.before-'+label+'.json')
            shutil.copy2(catalog, backup)
            temporary.chmod(0o644)
            os.replace(temporary, catalog)
        finally:
            temporary.unlink(missing_ok=True)
    return dict(scene=scene, catalog=str(catalog), previous_catalog=str(backup),
                bundle=checked['bundle'], gaussians=checked['model']['gaussians'],
                waypoints=len(checked['route']['waypoints']), dense_to_reference=checked['dense_to_reference'])


def relative_argument(root, value):
    value = Path(value)
    return str(value.resolve().relative_to(root)) if value.is_absolute() else str(value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', type=Path, default=ROOT)
    parser.add_argument('--catalog', type=Path)
    parser.add_argument('--vocabulary', type=Path, default=Path.home()/'ORB_SLAM3/Vocabulary/ORBvoc.txt')
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('list')
    check = commands.add_parser('check'); check.add_argument('scene', nargs='?')
    check.add_argument('--live', action='store_true', help='Verify reference assets without a replay recording')
    add = commands.add_parser('register')
    add.add_argument('scene'); add.add_argument('--bundle', type=Path, required=True)
    add.add_argument('--recording', type=Path)
    add.add_argument('--live-only', action='store_true', help='Register a live scene without its original recording')
    add.add_argument('--label'); add.add_argument('--port', type=int); add.add_argument('--namespace')
    add.add_argument('--imu-conversion', choices=('recorded','legacy-gyro-to-st','legacy-all-to-st'), default='recorded')
    add.add_argument('--max-fps', type=float, default=7.); add.add_argument('--replace', action='store_true')
    args = parser.parse_args()
    root = args.workspace.resolve(); catalog = args.catalog or catalog_path(root)
    entries = load_catalog(catalog, root)
    if args.command == 'list':
        print(json.dumps(entries, indent=2)); return
    if args.command == 'check':
        selected = {args.scene: entries[args.scene]} if args.scene else entries
        result = {}
        for name, entry in selected.items():
            checked = validate_scene(entry, root, args.vocabulary,
                require_recording=not (args.live or entry.get('live_only', False)))
            result[name] = dict(passed=True, gaussians=checked['model']['gaussians'],
                waypoints=len(checked['route']['waypoints']), dense_to_reference=checked['dense_to_reference'])
        print(json.dumps(result, indent=2)); return
    if args.recording is None and not args.live_only:
        parser.error('register requires --recording or --live-only')
    previous = entries.get(args.scene, {})
    ports = {e['mission_port'] for e in entries.values()}
    port = args.port if args.port is not None else previous.get('mission_port') or next(p for p in range(8091, 65536, 2) if p not in ports)
    entry = dict(label=args.label or previous.get('label', args.scene),
                 bundle=relative_argument(root, args.bundle),
                 mission_port=port, output_namespace=args.namespace or previous.get('output_namespace', f'/decxin/{args.scene}/reference'),
                 imu_conversion=args.imu_conversion, max_fps=args.max_fps)
    if args.recording is not None:
        entry['recording'] = relative_argument(root, args.recording)
    if args.live_only:
        entry['live_only'] = True
    print(json.dumps(register(root, catalog, args.scene, entry, replace=args.replace, vocabulary=args.vocabulary), indent=2))


if __name__ == '__main__':
    try:
        main()
    except (ValueError, OSError, KeyError, TypeError) as error:
        sys.exit('Scene update failed: '+str(error))
