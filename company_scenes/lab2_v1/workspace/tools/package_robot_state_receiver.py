#!/usr/bin/env python3
"""Bundle the UART reader and a supplied pySerial 3.5 wheel for an offline NX.

No packages are installed. Obtain the wheel on an internet-connected machine:
python3 -m pip download --no-deps --only-binary=:all: pyserial==3.5
"""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import shutil
import tarfile
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
INSTRUCTIONS = """Offline RobotState receiver (Ubuntu 18.04 / Python 3.6+)

Current yaw layout: A5 5B sync, 91 bytes for frame map. The measured sensor_yaw
is radians, the heading of camera optical +Z projected into map XY:
0 along +X, +pi/2 along +Y. task_yaw remains the requested goal heading.
The old A5 5A / 87-byte packet is rejected. Update both endpoints together.
Native UART receivers use their own /dev/ttyS* or /dev/ttyAMA* path; the USB
VID:PID discovery example below applies only to the previous NX USB adapter.

Includes pySerial 3.5 as local Python source, with its upstream license.
No apt, pip, sudo installation, internet, or ROS is needed for JSON output.
The NX still needs Python 3, the adapter's kernel driver, and serial permissions.

Copy robot_state_receiver_nx_offline.tar.gz to the NX home directory, then:

  tar -xzf ~/robot_state_receiver_nx_offline.tar.gz -C ~
  cd ~/robot_state_receiver
  python3 -m serial.tools.list_ports -v '1A86:7523'
  RECEIVER_PORT="$(python3 -m serial.tools.list_ports -q '1A86:7523' | awk 'NF {print $1}')"
  test -c "$RECEIVER_PORT" && python3 read_robot_state_serial.py --device "$RECEIVER_PORT" --baud 115200

Run port discovery from this directory so Python finds the bundled serial module.
The awk step removes the padding in pySerial's printed device names.
If multiple adapters match, select the actual device shown in the verbose list.
Keep the Orange Pi slam_telemetry.launch.py running during reception.
Decoded packets appear as JSON lines, not ROS 1 topics in rostopic list.
BUILD_INFO.json is a software manifest, not received telemetry. The reader does
not create a data file by default. Append | tee -a robot_state.jsonl to its command
to display and save telemetry. The Receiving RobotState startup banner is stderr;
it confirms the serial port opened, independently of receiving valid packets.

Permission denied: if the TTY belongs to dialout, an administrator can run
sudo usermod -aG dialout "$USER"; then log out and back in. This needs no internet.
If no TTY appears, inspect the NX's ch341 driver; lsusb alone is not a serial port.
Do not open the same port concurrently with a serial terminal or another reader.
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pyserial-wheel', type=Path, required=True)
    parser.add_argument('--output', type=Path,
                        default=ROOT / 'output_decxin/robot_state_receiver_yaw_20261108_offline.tar.gz')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix='robot-state-offline-') as temporary:
        bundle = Path(temporary) / 'robot_state_receiver'
        bundle.mkdir()
        for source in (ROOT / 'tools/read_robot_state_serial.py',
                       ROOT / 'src/uav_super_bridge/scripts/robot_state_serial_protocol.py'):
            shutil.copy2(source, bundle / source.name)
        with zipfile.ZipFile(args.pyserial_wheel) as wheel:
            # Pin the tested pure-Python dependency and retain its license.
            metadata = wheel.read('pyserial-3.5.dist-info/METADATA')
            if b'Name: pyserial\n' not in metadata or b'Version: 3.5\n' not in metadata:
                raise ValueError('Expected the upstream pySerial 3.5 wheel')
            for name in wheel.namelist():
                if name.startswith('serial/') and name.endswith('.py'):
                    parts = Path(name).parts
                    if '..' in parts:
                        raise ValueError('Unsafe wheel path: ' + name)
                    target = bundle / name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(wheel.read(name))
            (bundle / 'pyserial-METADATA.txt').write_bytes(metadata)
        # The v3.5 PyPI wheel omits LICENSE.txt; retain the license from its tag:
        # https://github.com/pyserial/pyserial/blob/v3.5/LICENSE.txt
        shutil.copy2(ROOT / 'tools/licenses/pyserial-3.5.txt', bundle / 'pyserial-LICENSE.txt')
        if not (bundle / 'serial/serialposix.py').is_file():
            raise ValueError('Wheel is missing the Linux serial backend')
        for source in bundle.rglob('*.py'):
            ast.parse(source.read_text(encoding='utf-8-sig'), filename=str(source), feature_version=(3, 6))
        (bundle / 'README.txt').write_text(INSTRUCTIONS.replace(
            'robot_state_receiver_nx_offline.tar.gz', args.output.name))
        (bundle / 'BUILD_INFO.json').write_text(json.dumps({
            'protocol': 'A5 5B / float32 + sensor_yaw / CRC32-ISO-HDLC',
            'packet_bytes_for_map': 91,
            'pyserial_version': '3.5', 'python_minimum': '3.6',
            'wheel_sha256': hashlib.sha256(args.pyserial_wheel.read_bytes()).hexdigest(),
            'file_sha256': {str(p.relative_to(bundle)): hashlib.sha256(p.read_bytes()).hexdigest()
                            for p in sorted(bundle.rglob('*')) if p.is_file()},
        }, indent=2) + '\n')
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(args.output, 'w:gz') as archive:
            archive.add(bundle, arcname=bundle.name)
    print(str(args.output.resolve()))
    print('Bytes:', args.output.stat().st_size)
    print('SHA256:', hashlib.sha256(args.output.read_bytes()).hexdigest())


if __name__ == '__main__':
    main()
