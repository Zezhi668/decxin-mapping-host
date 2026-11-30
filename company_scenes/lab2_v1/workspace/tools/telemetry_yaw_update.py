#!/usr/bin/env python3
"""Package/install the offline yaw update on the existing Ubuntu 22.04 OPi clones."""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import shlex
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import uuid

ROOT = Path(__file__).resolve().parents[1]
PREFIXES = ('orb_slam3_si/install_interfaces', 'install_uav_bridge/robot_interfaces')
BRIDGE_LIB = 'install_uav_bridge/uav_super_bridge/lib/uav_super_bridge/'
SOURCES = (
    'src/robot_interfaces/msg/RobotState.msg',
    'src/robot_interfaces/include/robot_interfaces/camera_yaw.hpp',
    'src/robot_interfaces/include/robot_interfaces/robot_state_telemetry.hpp',
    'src/uav_super_bridge/scripts/robot_state_serial_protocol.py',
    'src/uav_super_bridge/scripts/robot_state_serial_node.py',
    'src/uav_super_bridge/src/uav_super_bridge_node.cpp',
    'src/uav_super_bridge/README.md', 'orb_slam3_si/src/stereo_node.cpp',
    'orb_slam3_si/README.md', 'orb_slam3_si/COMMUNICATION.md', 'orb_slam3_si/docs/README.md',
    'orb_slam3_si/tests/telemetry_test.cpp', 'orb_slam3_si/tests/telemetry_overrides_test.cpp',
    'tests/test_robot_state_serial_protocol.py', 'tests/test_robot_state_float32.py',
    'tools/read_robot_state_serial.py', 'tools/telemetry_yaw_update.py',
    'start_orb_slam3_si.sh', 'run_company_slam.sh', 'docker/opi5plus/TELEMETRY_UPDATE.md',
)
BINARIES = (
    'orb_slam3_si/install/lib/orb_slam3_si/orb_slam3_si_node',
    'orb_slam3_si/build/runtime/orb_slam3_si_node',
    BRIDGE_LIB + 'uav_super_bridge_node', BRIDGE_LIB + 'robot_state_serial_node.py',
    BRIDGE_LIB + 'robot_state_serial_protocol.py',
)
ABI_FILES = ('orb_slam3_si/install/lib/libsi_core.so',
             'orb_slam3_si/install/lib/libDBoW2.so', 'orb_slam3_si/install/lib/libg2o.so',
             'orb_slam3_si/build/runtime/libsi_core.so')
CHECKS = ('si_telemetry_test', 'si_telemetry_overrides_test')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest() if hasattr(hashlib, 'file_digest') else hashlib.sha256(source.read()).hexdigest()


def allowed(relative):
    path = Path(relative)
    return (not path.is_absolute() and '..' not in path.parts and
            (relative in (*SOURCES, *BINARIES) or
             any(path.is_relative_to(prefix) for prefix in PREFIXES)))


def destination(root, relative):
    require(allowed(relative), 'Unexpected update path: ' + relative)
    path = root / relative
    require(path.parent.resolve().is_relative_to(root) and path.parent.resolve() == path.parent,
            'Update parent must not traverse a symlink: ' + relative)
    require(not path.is_dir(), 'Expected a file, found directory: ' + relative)
    return path


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')


def atomic_copy(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix='.' + target.name + '.yaw-', dir=target.parent)
    os.close(handle)
    try:
        shutil.copy2(source, temporary)
        os.replace(temporary, target)
    finally:
        Path(temporary).unlink(missing_ok=True)


def stopped():
    critical = {'orb_slam3_si_node', 'orbslam3_decxin_node', 'decxin_driver',
                'uav_super_bridge_node', 'robot_state_serial_node.py'}
    running = []
    for process in Path('/proc').glob('[0-9]*'):
        try:
            arguments = (process/'cmdline').read_bytes().split(b'\0')[:4]
        except (OSError, PermissionError):
            continue
        if any(Path(os.fsdecode(arg)).name in critical for arg in arguments if arg):
            running.append(process.name)
    require(not running, 'Stop camera/SLAM/serial sessions first (PIDs: ' + ', '.join(running) + ').')


@contextmanager
def workspace_lock(root):
    with (root/'.si-live.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError('A live SLAM session or another update owns .si-live.lock; stop it first.')
        stopped()
        yield


def validate(bundle, root, check_platform=True):
    manifest = json.loads((bundle/'manifest.json').read_text())
    require(manifest.get('format') == 1 and manifest.get('protocol') == 'A5 5B', 'Unexpected update manifest')
    require(root == Path(manifest['workspace']), 'This compiled kit requires workspace ' + manifest['workspace'])
    if check_platform:
        require(platform.machine() == 'aarch64' and sys.version_info[:2] == (3, 10),
                'This kit requires ARM64 Ubuntu 22.04 / Python 3.10, as on the migrated OPis.')
        release = dict(line.split('=', 1) for line in Path('/etc/os-release').read_text().splitlines() if '=' in line)
        require(release.get('ID', '').strip('"') == 'ubuntu' and release.get('VERSION_ID', '').strip('"') == '22.04',
                'This kit targets the existing Ubuntu 22.04 NVMe clones.')
    for relative in ('install_decxin/local_setup.bash', 'install_uav_bridge/local_setup.bash',
                     'orb_slam3_si/install/local_setup.bash'):
        require((root/relative).is_file(), 'Existing runtime missing: ' + relative)
    require(set((*SOURCES, *BINARIES)).issubset(manifest['files']), 'Incomplete update payload')
    for relative, record in manifest['files'].items():
        destination(root, relative)
        source = bundle/'payload'/relative
        require(not source.is_symlink() and source.resolve() == source and source.is_file(),
                'Missing/unsafe payload file: ' + relative)
        require(digest(source) == record['sha256'], 'Payload checksum mismatch: ' + relative)
        require(record['mode'] in (0o644, 0o755), 'Unexpected payload mode: ' + relative)
    for relative, expected in manifest['checks'].items():
        path = bundle/'checks'/relative
        require(Path(relative).name == relative and not path.is_symlink() and path.is_file() and digest(path) == expected,
                'Check-file checksum mismatch: ' + relative)
    for relative, expected in manifest['abi_sha256'].items():
        require(relative in ABI_FILES, 'Unexpected ABI path')
        path = root/relative
        require(path.is_file() and digest(path) == expected,
                'SLAM native library differs: ' + relative + '. Use a kit built for this runtime; no files replaced.')
    return manifest


def library_check(bundle, root):
    paths = [bundle/'payload'/prefix/'lib' for prefix in PREFIXES]
    paths += [root/'orb_slam3_si/install/lib', Path('/opt/ros/humble/lib'), Path('/usr/local/lib')]
    environment = dict(os.environ, LD_LIBRARY_PATH=':'.join(map(str, paths)) + ':' + os.environ.get('LD_LIBRARY_PATH', ''))
    for relative in (BINARIES[0], BRIDGE_LIB+'uav_super_bridge_node'):
        result = subprocess.run(['ldd', str(bundle/'payload'/relative)], env=environment,
                                text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=30)
        require(result.returncode == 0 and 'not found' not in result.stdout,
                'Runtime library check failed for ' + relative + ':\n' + result.stdout)


def backup_files(root, relatives):
    label = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '_' + uuid.uuid4().hex[:8]
    backup = root/'output/telemetry_yaw_update/backups'/label
    backup.mkdir(parents=True)
    records = {}
    for relative in relatives:
        path = destination(root, relative)
        if path.is_symlink():
            records[relative] = {'kind': 'symlink', 'target': os.readlink(path)}
        elif path.exists():
            require(path.is_file(), 'Expected regular target file: ' + relative)
            atomic_copy(path, backup/'files'/relative)
            records[relative] = {'kind': 'file', 'sha256': digest(path)}
        else:
            records[relative] = {'kind': 'absent'}
    write_json(backup/'backup.json', {'workspace': str(root), 'files': records, 'state': 'prepared'})
    return backup, records


def restore(root, backup, records):
    # Validate the entire backup before restoring any file.
    for relative, record in records.items():
        destination(root, relative)
        require(record['kind'] in ('file', 'symlink', 'absent'), 'Unexpected backup entry')
        if record['kind'] == 'file':
            require(digest(backup/'files'/relative) == record['sha256'], 'Backup checksum mismatch: ' + relative)
    for relative, record in records.items():
        path = destination(root, relative)
        if record['kind'] == 'file':
            atomic_copy(backup/'files'/relative, path)
        elif record['kind'] == 'symlink':
            path.unlink(missing_ok=True)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.symlink_to(record['target'])
        else:
            path.unlink(missing_ok=True)


def postcheck(bundle, root, backup):
    script = r'''set -e
source /opt/ros/humble/setup.bash
source "$1/install_decxin/local_setup.bash"
source "$1/install_uav_bridge/local_setup.bash"
source "$1/orb_slam3_si/install/local_setup.bash"
export ROS_LOCALHOST_ONLY=1 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export ROS_LOG_DIR="$3/ros_logs" ROS_DOMAIN_ID="$4"
python3 "$2/payload/tests/test_robot_state_serial_protocol.py"
python3 "$2/payload/tests/test_robot_state_float32.py"
"$2/checks/si_telemetry_test"
"$2/checks/si_telemetry_overrides_test" --ros-args --params-file "$2/checks/telemetry_test.yaml" -p telemetry_test_enabled:=false
"$2/checks/si_telemetry_overrides_test" --ros-args --params-file "$2/checks/telemetry_test.yaml" -p telemetry_test_enabled:=true
bash "$1/run_company_slam.sh" --check
'''
    with (backup/'checks.log').open('w') as log:
        result = subprocess.run(['bash', '-c', script, 'telemetry-yaw-check', str(root), str(bundle),
                                 str(backup), str(180 + os.getpid() % 40)],
                                stdout=log, stderr=subprocess.STDOUT, timeout=180)
    require(result.returncode == 0, 'Installed telemetry checks failed; see ' + str(backup/'checks.log'))


def install(bundle, root, manifest, checker=postcheck):
    backup, records = backup_files(root, manifest['files'])
    print('Backup: ' + str(backup), flush=True)
    try:
        for relative in manifest['files']:
            target = destination(root, relative)
            atomic_copy(bundle/'payload'/relative, target)
            target.chmod(manifest['files'][relative]['mode'])
        checker(bundle, root, backup)
    except BaseException:
        restore(root, backup, records)
        write_json(backup/'result.json', {'state': 'rolled_back', 'workspace': str(root)})
        print('Previous files restored. Check log: ' + str(backup/'checks.log'), file=sys.stderr)
        raise
    write_json(backup/'result.json', {'state': 'installed', 'protocol': 'A5 5B',
                                     'packet_bytes_for_map': 91, 'workspace': str(root)})
    print('Yaw update installed and checked. Camera and UART were not opened.')
    print('Rollback: ' + shlex.join(['python3', str(bundle/'telemetry_yaw_update.py'),
                                   'rollback', str(backup), '--workspace', str(root)]))
    return backup


def package(root, output):
    require(not output.exists(), 'Archive already exists; choose a new filename.')
    report = json.loads((root/'tests/results/robot_state_uart_yaw_20261108/validation.json').read_text())
    require(report['passed'], 'First validate the yaw runtime on the source OPi.')
    for relative, expected in report['source_sha256'].items():
        require(digest(root/relative) == expected, 'Source changed since yaw validation: ' + relative)
    relatives = set((*SOURCES, *BINARIES))
    for prefix in PREFIXES:
        relatives.update(str(p.relative_to(root)) for p in (root/prefix).rglob('*')
                         if p.is_file() and '__pycache__' not in p.parts and p.suffix != '.pyc')
    with tempfile.TemporaryDirectory(prefix='telemetry-yaw-kit-') as temporary:
        kit = Path(temporary)/'telemetry-yaw-update'
        records = {}
        for relative in sorted(relatives):
            require(allowed(relative), 'Unexpected package path: ' + relative)
            target = kit/'payload'/relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(root/relative, target)
            target.chmod(0o755 if target.stat().st_mode & 0o111 else 0o644)
            records[relative] = {'sha256': digest(target), 'mode': stat.S_IMODE(target.stat().st_mode)}
        checks = kit/'checks'; checks.mkdir()
        for name in CHECKS:
            shutil.copy2(root/'orb_slam3_si/build/runtime'/name, checks/name)
        (checks/'telemetry_test.yaml').write_text('orb_slam3_si:\n  ros__parameters:\n'
            '    fake_self_check_status: 1\n    fake_trajectory_position: [4.0, 5.0, 6.0]\n'
            '    fake_trajectory_velocity: [0.1, 0.2, 0.3]\n')
        shutil.copy2(root/'tools/telemetry_yaw_update.py', kit/'telemetry_yaw_update.py')
        shutil.copy2(root/'docker/opi5plus/TELEMETRY_UPDATE.md', kit/'README.md')
        (kit/'install.sh').write_text('#!/usr/bin/env bash\nset -euo pipefail\n'
            'kit_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"\n'
            'action=install\nif [[ "${1:-}" == --check ]]; then action=check; shift; fi\n'
            'cd "$kit_dir"\nsha256sum --quiet -c SHA256SUMS\n'
            'exec python3 "$kit_dir/telemetry_yaw_update.py" "$action" "$kit_dir" '
            '--workspace "${1:-/home/gkk/ros2_ws}"\n')
        (kit/'install.sh').chmod(0o755)
        write_json(kit/'manifest.json', {'format': 1, 'protocol': 'A5 5B', 'packet_bytes_for_map': 91,
            'workspace': str(root), 'files': records,
            'checks': {p.name: digest(p) for p in sorted(checks.iterdir())},
            'abi_sha256': {name: digest(root/name) for name in ABI_FILES}})
        integrity = sorted(p for p in kit.rglob('*') if p.is_file())
        (kit/'SHA256SUMS').write_text(''.join(digest(p)+'  '+str(p.relative_to(kit))+'\n' for p in integrity))
        output.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(output, 'w:gz') as archive:
            archive.add(kit, arcname=kit.name)
    output.with_name(output.name+'.sha256').write_text(digest(output)+'  '+output.name+'\n')
    print(str(output) + '\nBytes: ' + str(output.stat().st_size))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    pack = commands.add_parser('package', help='Create an offline kit from the validated source OPi')
    pack.add_argument('--output', type=Path, required=True)
    pack.add_argument('--workspace', type=Path, default=ROOT)
    for name in ('check', 'install', 'rollback'):
        command = commands.add_parser(name)
        command.add_argument('directory', type=Path)
        command.add_argument('--workspace', type=Path, default=Path('/home/gkk/ros2_ws'))
    args = parser.parse_args()
    root = args.workspace.expanduser().resolve()
    if args.command == 'package':
        package(root, args.output.expanduser().resolve())
        return
    directory = args.directory.expanduser().resolve()
    with workspace_lock(root):
        if args.command == 'rollback':
            saved = json.loads((directory/'backup.json').read_text())
            require(saved['workspace'] == str(root), 'Backup belongs to another workspace.')
            restore(root, directory, saved['files'])
            print('Restored previous telemetry files from ' + str(directory))
        else:
            manifest = validate(directory, root)
            library_check(directory, root)
            print('Compatible ARM64 runtime; payload hashes and libraries checked. A5 5B, 91 bytes for map.')
            if args.command == 'install':
                install(directory, root, manifest)


if __name__ == '__main__':
    try:
        main()
    except (ValueError, OSError, subprocess.SubprocessError) as error:
        print('Telemetry update: ' + str(error), file=sys.stderr)
        sys.exit(1)
