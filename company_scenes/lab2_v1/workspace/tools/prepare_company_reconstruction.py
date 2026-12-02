#!/usr/bin/env python3
"""Operator: replay a received stereo+IMU bag and prepare frozen SI 3DGS inputs.

Run on our SI/ROS workstation, without a connected camera or UART. GPU training
is a separate step on the RTX workstation. The company need only send its
finalized bag, including the recording-time calibration in decxin/.
"""
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mapping_host.offline.import_si_reference import inspect_si_run, import_reference
from tools.decxin_dense_map import digest, load_trajectory


def scene_id(value):
    if not re.fullmatch('[a-z][a-z0-9_]*', value) or value in ('stop', 'both', 'all', 'status'):
        raise argparse.ArgumentTypeError('Use a lowercase scene ID, e.g. new_scene')
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bag', type=Path)
    parser.add_argument('--scene', type=scene_id, required=True)
    parser.add_argument('--output', type=Path, required=True, help='New working directory; failed runs are retained')
    parser.add_argument('--calibration-profile', choices=('decxin_01', 'decxin_02', 'decxin_03'),
                        help='Optional checksum assertion; the bag snapshot is always authoritative')
    parser.add_argument('--map-id', type=int)
    parser.add_argument('--init-kf-id', type=int)
    parser.add_argument('--max-fps', type=float, default=10.)
    parser.add_argument('--check', action='store_true', help='Validate bag/runtime without replay or output')
    args = parser.parse_args()
    if (args.map_id is None) != (args.init_kf_id is None):
        parser.error('Supply both --map-id and --init-kf-id')
    output, bag = args.output.expanduser().resolve(), args.bag.expanduser().resolve()
    if output.exists():
        parser.error('Choose a new output directory; existing data is preserved')
    sparse = output/'sparse'
    command = ['bash', str(ROOT/'tools/build_company_sparse_map.sh'), str(bag),
               '--output', str(sparse), '--max-fps', str(args.max_fps)]
    if args.calibration_profile:
        command += ['--calibration-profile', args.calibration_profile]
    subprocess.run(command+['--check'], cwd=ROOT, check=True)
    if args.check:
        print(json.dumps(dict(passed=True, scene=args.scene, bag=str(bag),
            scope='Bag and SI runtime preflight only; initialization and reconstruction need actual replay/training',
            stages=['SI full-bag replay', 'Final-map selection', 'Rectified keyframe export',
                    'Frozen SI import for GPU training']), indent=2))
        return
    # build_company_sparse_map.sh explicitly uses these installed defaults.
    # Bind the vocabulary used by SI, rather than assigning a new vocabulary
    # identity to its atlas at the end of GPU training.
    runtime_files = dict(vocabulary=Path.home()/'ORB_SLAM3/Vocabulary/ORBvoc.txt',
        executable=ROOT/'orb_slam3_si/install/lib/orb_slam3_si/orb_slam3_si_node',
        settings=bag/'decxin/decxin_slam.yaml')
    runtime_hashes = {name+'_sha256': digest(path) for name, path in runtime_files.items()}
    output.mkdir(parents=True)
    marker = output/'.incomplete'
    marker.write_text('SI/export preparation in progress. Inspect logs if this remains.\n')
    subprocess.run(command, cwd=ROOT, check=True)
    if any(digest(path) != runtime_hashes[name+'_sha256'] for name, path in runtime_files.items()):
        raise ValueError('Vocabulary, executable or calibration changed during SI replay')
    (sparse/'run/SI_RuntimeIdentity.json').write_text(json.dumps(runtime_hashes, indent=2)+'\n')
    si = inspect_si_run(sparse, args.map_id, args.init_kf_id)
    stamps, _ = load_trajectory(si['files']['trajectory'])
    if len(stamps) < 20:
        raise ValueError('Fewer than 20 final keyframes: insufficient for the return-bundle registration gates')
    exporter = [sys.executable, str(ROOT/'tools/decxin_dense_map.py'), 'export', str(bag),
        '--trajectory', str(si['files']['trajectory']), '--atlas', str(si['files']['atlas']),
        '--frame-id', f"visual_map_{si['map_id']}_{si['init_kf_id']}", '--trajectory-clock', 'shifted',
        '--settings', str(si['files']['settings']), '--output', str(output/'keyframes')]
    # ROS environment is local to this child. Positional arguments preserve
    # arbitrary paths without interpolating shell code.
    subprocess.run(['bash', '-c', 'set -e; source /opt/ros/humble/setup.bash; exec "$@"',
                    'si-keyframe-export', *exporter], cwd=ROOT, check=True)
    imported = import_reference(sparse, output/'keyframes', output/'reference', si['map_id'], si['init_kf_id'])
    result = dict(scene=args.scene, bag=str(bag), settings_sha256=digest(bag/'decxin/decxin_slam.yaml'),
                  sparse_run=str(sparse), **imported, gaussian_trained=False,
                  next_step='Copy reference/ and the matching ORBvoc.txt to the mapping host. Run offline/run_pipeline.sh with the dataset, native and new experiment directories.')
    (output/'Prepared.json').write_text(json.dumps(result, indent=2)+'\n')
    marker.unlink()
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    try:
        main()
    except (ValueError, OSError, KeyError, subprocess.CalledProcessError) as error:
        sys.exit('Company reconstruction preparation failed: '+str(error))
