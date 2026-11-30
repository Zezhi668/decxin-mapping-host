#!/usr/bin/env python3
"""Combine the two immutable, validated component kits into one offline update."""
import argparse
import importlib.util
import json
from pathlib import Path
import shutil
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('company_update', ROOT / 'docker/opi5plus/install_company_update.py')
update = importlib.util.module_from_spec(spec)
spec.loader.exec_module(update)


def extract_component(archive_path, destination, top):
    expected, name = archive_path.with_name(archive_path.name + '.sha256').read_text().strip().split('  ', 1)
    update.require(name == archive_path.name and update.sha(archive_path) == expected,
                   'Component archive checksum mismatch: ' + str(archive_path))
    with tarfile.open(archive_path, 'r:gz') as archive:
        for member in archive:
            path = Path(member.name)
            update.require(not path.is_absolute() and '..' not in path.parts and path.parts[0] == top,
                           'Unsafe component archive path: ' + member.name)
            target = destination.joinpath(*path.parts[1:])
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                update.require(member.isfile(), 'Component archive must contain only files/directories')
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.extractfile(member) as source, target.open('wb') as output:
                    shutil.copyfileobj(source, output)
                target.chmod(0o755 if member.mode & 0o111 else 0o644)
    return expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--yaw-kit', type=Path, default=ROOT / 'output/updates/decxin-telemetry-yaw-arm64-20261108.tar.gz')
    parser.add_argument('--scene-kit', type=Path, default=ROOT / 'output/updates/decxin-live-scenes-20261108.tar.gz')
    args = parser.parse_args()
    output = args.output.resolve()
    update.require(not output.exists() and not output.with_name(output.name + '.sha256').exists(),
                   'Choose a new filename; existing deliveries are preserved')
    with tempfile.TemporaryDirectory(prefix='company-update-') as temporary:
        kit = Path(temporary) / 'decxin-company-update'
        kit.mkdir()
        component_hashes = dict(
            telemetry=extract_component(args.yaw_kit.resolve(), kit / 'telemetry', 'telemetry-yaw-update'),
            scenes=extract_component(args.scene_kit.resolve(), kit / 'scenes', 'decxin-demo-scenes'))
        scene_manifest = json.loads((kit / 'scenes/manifest.json').read_text())
        update.require(scene_manifest.get('features', {}).get('live_only_scenes') is True,
                       'The complete pipeline needs a freshly validated live-scene component')
        extras = {}
        for relative in update.EXTRAS:
            target = kit / 'payload' / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / relative, target)
            target.chmod(0o755 if relative.endswith('.sh') else 0o644)
            extras[relative] = update.sha(target)
        profiles = {}
        for unit in update.UNITS:
            prefix = Path('calibration/decxin/units') / unit
            records = {}
            for source in sorted((ROOT / prefix).rglob('*')):
                if not source.is_file() or '__pycache__' in source.parts:
                    continue
                update.require(not source.is_symlink(), 'Calibration sources must be regular files')
                relative = str(source.relative_to(ROOT))
                target = kit / 'payload' / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target); target.chmod(0o644)
                records[relative] = update.sha(target)
            profiles[unit] = records
        handoff = kit / 'handoff'
        shutil.copytree(ROOT / 'output_decxin/robot_state_interface_yaw_20261108', handoff)
        for source, name in (
            (ROOT / 'orb_slam3_si/COMMUNICATION.md', 'COMMUNICATION.md'),
            (ROOT / 'src/uav_super_bridge/scripts/robot_state_serial_protocol.py', 'robot_state_serial_protocol.py'),
            (ROOT / 'output_decxin/robot_state_receiver_yaw_20261108.tar.gz', 'robot_state_receiver_yaw_20261108.tar.gz'),
            (ROOT / 'output_decxin/robot_state_receiver_yaw_20261108_offline.tar.gz', 'robot_state_receiver_yaw_20261108_offline.tar.gz'),
        ):
            shutil.copy2(source, handoff / name)
        for path in handoff.rglob('*'):
            if path.is_file():
                path.chmod(0o644)
        shutil.copy2(ROOT / 'docker/opi5plus/install_company_update.py', kit / 'install.py')
        shutil.copy2(ROOT / 'docker/opi5plus/COMPANY_UPDATE.md', kit / 'README.md')
        (kit / 'install.sh').write_text(
            '#!/usr/bin/env bash\nset -euo pipefail\n'
            'kit_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"\n'
            'cd "$kit_dir"\nsha256sum --quiet -c SHA256SUMS\n'
            'exec python3 "$kit_dir/install.py" "$@"\n')
        (kit / 'install.sh').chmod(0o755)
        (kit / 'manifest.json').write_text(json.dumps(dict(
            version=1, kind='decxin-company-update', protocol='A5 5B',
            component_archive_sha256=component_hashes, extras=extras, profiles=profiles), indent=2) + '\n')
        (kit / 'SHA256SUMS').write_text(''.join(
            update.sha(path) + '  ' + str(path.relative_to(kit)) + '\n'
            for path in sorted(kit.rglob('*')) if path.is_file()))
        update.verify_kit(kit)
        output.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(output, 'w:gz') as archive:
            archive.add(kit, arcname=kit.name)
    output.with_name(output.name + '.sha256').write_text(update.sha(output) + '  ' + output.name + '\n')
    print(str(output) + '\nBytes: ' + str(output.stat().st_size) + '\nSHA256: ' + update.sha(output))


if __name__ == '__main__':
    main()
