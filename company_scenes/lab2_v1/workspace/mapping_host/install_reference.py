#!/usr/bin/env python3
"""Install and verify the sparse portion of a reference bundle on the OPi."""
import argparse
import json
from pathlib import Path
import shutil

from package_reference import sha256


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('bundle', type=Path)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--vocabulary', type=Path, required=True)
    p.add_argument('--atlas-from', type=Path, help='Reuse an existing atlas only if its SHA256 matches the new bundle')
    p.add_argument('--dense-model-location', help='Location of the complete dense map on the ground host')
    a = p.parse_args()
    source, output = a.bundle.resolve(), a.output.resolve()
    if output.exists():
        raise ValueError('Choose a new installation directory')
    manifest = json.loads((source/'reference_bundle.json').read_text())
    if sha256(a.vocabulary) != manifest['vocabulary_sha256']:
        raise ValueError('Vocabulary differs from the reference builder')
    if manifest['artifacts']['atlas/Map.osa']['sha256'] != manifest['bundle_id']:
        raise ValueError('Atlas identity is inconsistent')
    artifacts = {}
    for name, expected in manifest['artifacts'].items():
        if name.startswith(('gaussian/', 'dense/')):
            continue
        path = Path(name)
        if path.is_absolute() or '..' in path.parts:
            raise ValueError('Invalid bundle artifact path')
        original = a.atlas_from if name == 'atlas/Map.osa' and a.atlas_from else source/path
        if (not original.is_file() or original.stat().st_size != expected['bytes']
                or sha256(original) != expected['sha256']):
            raise ValueError('Reference artifact failed verification: '+name)
        artifacts[name] = original
    output.mkdir(parents=True)
    for name, original in artifacts.items():
        target = output/name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(original, target)
        if sha256(target) != manifest['artifacts'][name]['sha256']:
            raise ValueError('Installed file failed verification: '+name)
    shutil.copyfile(source/'reference_bundle.json', output/'reference_bundle.json')
    report = {'bundle_id': manifest['bundle_id'], 'mapper': manifest['mapper'],
              'verified_artifacts': list(artifacts), 'vocabulary_sha256_verified': True,
              'dense_model_location': a.dense_model_location, 'local_frame_assigned': manifest['local_frame'] is not None,
              'atlas_reused_by_hash': bool(a.atlas_from),
              'runtime_started': False, 'live_localization_validated': False}
    (output/'OnboardInstallation.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
