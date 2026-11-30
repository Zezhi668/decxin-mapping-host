#!/usr/bin/env python3
"""Create a small offline scene-manager kit, excluding map and recording data."""
import argparse
import importlib.util
import json
from pathlib import Path
import shutil
import tarfile
import tempfile

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('scene_installer',ROOT/'docker/opi5plus/install_scene_update.py')
installer=importlib.util.module_from_spec(spec);spec.loader.exec_module(installer)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();output=args.output.resolve()
    if output.exists():raise ValueError('Choose a new archive name; existing deliveries are preserved')
    with tempfile.TemporaryDirectory(prefix='demo-scene-kit-') as temporary:
        kit=Path(temporary)/'decxin-demo-scenes';kit.mkdir()
        files={}
        for relative in installer.FILES:
            target=kit/'payload'/relative;target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(ROOT/relative,target);target.chmod(0o644);files[relative]=installer.sha(target)
        shutil.copy2(ROOT/'docker/opi5plus/install_scene_update.py',kit/'install.py')
        shutil.copy2(ROOT/'docker/opi5plus/NEW_MAPS.md',kit/'README.md')
        (kit/'install.sh').write_text('#!/usr/bin/env bash\nset -euo pipefail\n'
            'kit_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"\n'
            'cd "$kit_dir"\nsha256sum --quiet -c SHA256SUMS\n'
            'exec python3 "$kit_dir/install.py" "${1:-/home/gkk/ros2_ws}"\n')
        (kit/'install.sh').chmod(0o755)
        (kit/'manifest.json').write_text(json.dumps(dict(version=1,files=files,
            features=dict(live_only_scenes=True, arbitrary_registered_scenes=True)),indent=2)+'\n')
        (kit/'SHA256SUMS').write_text(''.join(installer.sha(p)+'  '+str(p.relative_to(kit))+'\n'
            for p in sorted(kit.rglob('*')) if p.is_file()))
        output.parent.mkdir(parents=True,exist_ok=True)
        with tarfile.open(output,'w:gz') as archive:archive.add(kit,arcname=kit.name)
    output.with_name(output.name+'.sha256').write_text(installer.sha(output)+'  '+output.name+'\n')
    print(str(output)+'\nBytes: '+str(output.stat().st_size))


if __name__=='__main__':main()
