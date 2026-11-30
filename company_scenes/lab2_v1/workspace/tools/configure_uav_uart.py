#!/usr/bin/env python3
"""Inspect real Orange Pi header UARTs and prepare/enable one at the next boot.

Default: read-only system inspection and offline DTB validation; writes a report
under the workspace. --apply additionally needs root, backs up boot settings,
and configures the installed boot overlay. It never reboots or opens a UART.
"""
import argparse
from datetime import datetime, timezone
import difflib
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parents[1]
DT = Path('/proc/device-tree')
EXTLINUX = Path('/boot/extlinux/extlinux.conf')
UENV = Path('/boot/uEnv.txt')
FRAGMENT = Path('/etc/u-boot-menu/conf.d/99-uav-uarts.conf')
# Physical 40-pin header positions and verified RX/TX Rockchip pinmux tuples.
UARTS = {
    1: {'mux': 'm1', 'tx': 28, 'rx': 27, 'controller': '/serial@feb40000', 'pins': [[1, 15, 10], [1, 14, 10]]},
    3: {'mux': 'm1', 'tx': 16, 'rx': 18, 'controller': '/serial@feb60000', 'pins': [[3, 14, 10], [3, 13, 10]]},
    4: {'mux': 'm2', 'tx': 23, 'rx': 19, 'controller': '/serial@feb70000', 'pins': [[1, 10, 10], [1, 11, 10]]},
    6: {'mux': 'm1', 'tx': 8, 'rx': 10, 'controller': '/serial@feb90000', 'pins': [[1, 0, 10], [1, 1, 10]]},
    7: {'mux': 'm2', 'tx': 26, 'rx': 24, 'controller': '/serial@feba0000', 'pins': [[1, 12, 10], [1, 13, 10]]},
    8: {'mux': 'm1', 'tx': 35, 'rx': 40, 'controller': '/serial@febb0000', 'pins': [[3, 3, 10], [3, 2, 10]]},
}


def run(*args):
    return subprocess.check_output(args, text=True, stderr=subprocess.PIPE).strip()


def text_property(path):
    return path.read_bytes().rstrip(b'\0').decode()


def write_atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + '.', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(temporary, 0o644)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def boot_entries(config):
    """Compare current-kernel boot fields when regenerating the menu."""
    entries = {}
    label = None
    for line in config.splitlines():
        match = re.match(r'\s*(label|linux|initrd|append|fdtdir|fdt)\s+(.+)', line, re.I)
        if not match:
            continue
        key, value = match.group(1).lower(), match.group(2).strip()
        if key == 'label':
            label = value
            entries[label] = {}
        elif label is not None:
            entries[label][key] = value
    return {key: value for key, value in entries.items()
            if platform.release() in value.get('linux', '')}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--uart', type=int, choices=sorted(UARTS), default=3,
                        help='physical header UART controller (default: 3, current link on pins 16/18)')
    parser.add_argument('--apply', action='store_true', help='configure next boot; requires sudo; no reboot')
    parser.add_argument('--output', type=Path, help='report/preview directory inside the workspace')
    args = parser.parse_args()
    if args.apply and os.geteuid() != 0:
        parser.error(f'--apply needs root: run sudo python3 tools/configure_uav_uart.py --uart {args.uart} --apply')
    info = UARTS[args.uart]
    uart_name = f'UART{args.uart}_{info["mux"].upper()}'
    device = Path(f'/dev/ttyS{args.uart}')
    if args.output is None:
        args.output = ROOT / 'output_decxin' / ('uart_port_audit_20261021' if args.uart == 6 else f'uart{args.uart}_port_audit')
    model = text_property(DT / 'model')
    if model != 'Orange Pi 5 Plus':
        raise RuntimeError(f'Refusing board-specific boot settings on {model!r}')
    firmware = Path('/lib/firmware') / platform.release() / 'device-tree'
    base = firmware / 'rockchip/rk3588-orangepi-5-plus.dtb'
    overlay = firmware / f'rockchip/overlay/rk3588-uart{args.uart}-{info["mux"]}.dtbo'
    alias = text_property(DT / f'aliases/serial{args.uart}')
    status = text_property(DT / alias.lstrip('/') / 'status')
    if alias != info['controller']:
        raise RuntimeError(f'Unexpected {uart_name} alias: {alias}')
    before_extlinux = EXTLINUX.read_text()
    overlay_lists = [line.split()[1:] for line in before_extlinux.splitlines()
                     if re.match(r'\s*fdtoverlays\s+', line, re.I)]
    if not overlay_lists or any(items != overlay_lists[0] for items in overlay_lists):
        raise RuntimeError('Boot entries have different/missing overlay lists; review manually')
    # Preserve every existing overlay; reject unknown paths rather than dropping one.
    paths = [Path(item) if item.startswith('/') else firmware / item for item in overlay_lists[0]]
    if overlay not in paths:
        paths.append(overlay)
    relative = []
    for path in [base, *paths]:
        if not path.is_file():
            raise RuntimeError(f'Installed device-tree file missing: {path}')
        path.relative_to(firmware)  # Guard this host's supported boot layout.
    for path in paths:
        relative.append('device-tree/' + str(path.relative_to(firmware)))
    fragment = (f'# UAV telemetry: onboard {uart_name}, 40-pin TX={info["tx"]} RX={info["rx"]}, 3.3 V TTL.\n'
                '# Preserve existing overlays; applies to installed kernel firmware.\n'
                'U_BOOT_FDT_OVERLAYS_DIR="/lib/firmware/"\n'
                'U_BOOT_FDT_OVERLAYS="' + ' '.join(relative) + '"\n')
    # Keep the image's second boot-overlay configuration consistent.
    before_uenv = UENV.read_text()
    uenv_overlays = re.findall(r'^overlays=(.*)$', before_uenv, re.M)
    if len(uenv_overlays) != 1:
        raise RuntimeError('Expected exactly one overlays= entry in /boot/uEnv.txt')
    uenv_names = uenv_overlays[0].split()
    for path in paths:
        overlay_name = str(path.relative_to(firmware))
        if overlay_name not in uenv_names:
            uenv_names.append(overlay_name)
    uenv = re.sub(r'^overlays=.*$', 'overlays=' + ' '.join(uenv_names), before_uenv, flags=re.M)
    args.output.mkdir(parents=True, exist_ok=True)
    merged = args.output / f'uart{args.uart}_next_boot.dtb'
    run('fdtoverlay', '-i', str(base), '-o', str(merged), *map(str, paths))
    uart_path, pin_path = run('fdtget', '-t', 's', str(merged),
                             '/__symbols__', f'uart{args.uart}',
                             '/__symbols__', f'uart{args.uart}{info["mux"]}_xfer').splitlines()
    if run('fdtget', '-t', 's', str(merged), uart_path, 'status') != 'okay':
        raise RuntimeError(f'Offline overlay did not enable {uart_name}')
    mux = run('fdtget', '-t', 'x', str(merged), uart_path, 'pinctrl-0')
    if mux != run('fdtget', '-t', 'x', str(merged), pin_path, 'phandle'):
        raise RuntimeError(f'Offline UART pinmux is not {uart_name}')
    pins = [int(item) for item in run('fdtget', '-t', 'u', str(merged), pin_path, 'rockchip,pins').split()]
    if [pins[:3], pins[4:7]] != info['pins']:
        raise RuntimeError(f'Unexpected {uart_name} pins: {pins}')
    if 'rk3588-i2c4-m3.dtbo' in ' '.join(map(str, paths)):
        i2c_path = run('fdtget', '-t', 's', str(merged), '/__symbols__', 'i2c4')
        if run('fdtget', '-t', 's', str(merged), i2c_path, 'status') != 'okay':
            raise RuntimeError('Existing I2C4 overlay was not preserved')
    preview = re.sub(r'(?mi)^(\s*)fdtoverlays\s+.*$',
                     lambda m: m[1] + 'fdtoverlays ' + ' '.join(map(str, paths)), before_extlinux)
    (args.output / FRAGMENT.name).write_text(fragment)
    (args.output / 'extlinux.conf.preview').write_text(preview)
    (args.output / 'uEnv.txt.preview').write_text(uenv)
    (args.output / 'boot_changes.diff').write_text(''.join(
        ''.join(difflib.unified_diff(before.splitlines(True), after.splitlines(True), str(path), str(path)))
        for path, before, after in [(EXTLINUX, before_extlinux, preview), (UENV, before_uenv, uenv),
                                   (FRAGMENT, FRAGMENT.read_text() if FRAGMENT.exists() else '', fragment)]))
    ports = []
    for node in sorted(Path('/sys/class/tty').iterdir()):
        if not re.fullmatch(r'tty(?:S\d+|FIQ\d+|USB\d+|ACM\d+)', node.name):
            continue
        serial_device = Path('/dev') / node.name
        if serial_device.exists():
            ports.append({'device': str(serial_device), 'sysfs_device': str((node / 'device').resolve()),
                          'read_write_access': os.access(serial_device, os.R_OK | os.W_OK)})
    headers = []
    for number, header_info in UARTS.items():
        controller = text_property(DT / f'aliases/serial{number}')
        headers.append({'controller': f'UART{number}', 'rx_physical_pin': header_info['rx'],
                        'tx_physical_pin': header_info['tx'], 'device_after_enablement': f'/dev/ttyS{number}',
                        'current_device_tree_status': text_property(DT / controller.lstrip('/') / 'status')})
    processes = []
    for line in run('ps', '-eo', 'pid=,comm=,args=').splitlines():
        fields = line.split(None, 2)
        if len(fields) != 3 or fields[1] not in ('python3', 'ros2', 'robot_state_ser'):
            continue
        names = {Path(item).name for item in fields[2].split()}
        if names & {'robot_state_serial_node.py', 'slam_telemetry.launch.py'}:
            processes.append({'pid': int(fields[0]), 'command': fields[1]})
    console = subprocess.run(['systemctl', 'is-active', 'serial-getty@ttyFIQ0.service'],
                             capture_output=True, text=True, check=False).stdout.strip()
    report = {'inspected_utc': datetime.now(timezone.utc).isoformat(), 'model': model,
              'kernel': platform.release(), 'existing_ports': ports,
              'header_uarts': headers, 'telemetry_sender_processes_seen': processes,
              'ttyFIQ0_console_getty': console,
              'selected_hardware': uart_name, 'selected_device': str(device),
              'current_device_exists': device.exists(), 'current_device_tree_status': status,
              'tx_physical_pin': info['tx'], 'rx_physical_pin': info['rx'], 'ground_physical_pin': 6,
              'voltage': '3.3 V TTL', 'baud': 115200, 'data_bits': 8, 'parity': 'none', 'stop_bits': 1,
              'flow_control': 'none', 'protocol': 'RobotState float32 + sensor_yaw; A5 5B sync; little endian; CRC32/ISO-HDLC',
              'topic': '/uav/robot_state', 'rate_limit_hz': 50, 'packet_bytes_for_map_frame': 87,
              'offline_overlay_validated': True, 'boot_configuration_applied': False,
              'physical_transmission_tested': False, 'reboot_required_to_enable': status != 'okay'}
    if args.apply:
        backup = Path(f'/var/backups/uav-uart{args.uart}') / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        backup.mkdir(parents=True)
        saved = {path: path.read_bytes() if path.exists() else None for path in (EXTLINUX, UENV, FRAGMENT)}
        for index, (path, data) in enumerate(saved.items()):
            if data is not None:
                (backup / f'{index}_{path.name}').write_bytes(data)
        (backup / 'manifest.json').write_text(json.dumps({str(p): data is not None for p, data in saved.items()}, indent=2))
        try:
            write_atomic(FRAGMENT, fragment.encode())
            write_atomic(UENV, uenv.encode())
            run('/usr/sbin/u-boot-update')
            generated = EXTLINUX.read_text()
            if boot_entries(generated) != boot_entries(before_extlinux):
                raise RuntimeError('Boot generator changed current-kernel arguments or paths; rolled back')
            # This image's generator omits overlays from rescue entries. Preserve
            # the same UART/I2C overlays in the existing current-kernel entries.
            sections = re.split(r'(?m)(?=^label\s)', generated)
            for index, section in enumerate(sections):
                if (re.search(r'^label\s', section) and
                        re.search(r'^\s*linux\s+.*' + re.escape(platform.release()), section, re.M) and
                        not re.search(r'^\s*fdtoverlays\s', section, re.M | re.I)):
                    sections[index] = re.sub(r'(?mi)^(\s*fdtdir\s+[^\n]+)$',
                        lambda m: m[1] + '\n\tfdtoverlays ' + ' '.join(map(str, paths)), section)
            generated = ''.join(sections)
            write_atomic(EXTLINUX, generated.encode())
            lists = [line.split()[1:] for line in generated.splitlines()
                     if re.match(r'\s*fdtoverlays\s+', line, re.I)]
            if len(lists) < len(overlay_lists) or any(str(overlay) not in items for items in lists):
                raise RuntimeError(f'Generated boot configuration lacks {uart_name} overlay; rolled back')
            if any(not set(map(str, paths)).issubset(items) for items in lists):
                raise RuntimeError('Generated boot configuration lost an existing overlay; rolled back')
        except Exception:
            for path, data in saved.items():
                if data is None:
                    path.unlink(missing_ok=True)
                else:
                    write_atomic(path, data)
            raise
        report.update(boot_configuration_applied=True, backup_directory=str(backup))
    (args.output / 'hardware_report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))
    print('No UART was opened. No device was rebooted.')
    if status != 'okay':
        print(f'{uart_name} is disabled in the running kernel. Apply the boot configuration, then reboot manually.')
    if not args.apply:
        print(f'Preview: {args.output}/boot_changes.diff')
        print(f'Enable next boot: sudo python3 {Path(__file__).resolve()} --uart {args.uart} --apply')


if __name__ == '__main__':
    main()
