#!/usr/bin/env python3
"""Stop the boot recorder with Ctrl+Alt+S, including before desktop login."""
import argparse
import selectors
import subprocess
import time

from evdev import InputDevice, ecodes as e, list_devices

CTRL = {e.KEY_LEFTCTRL, e.KEY_RIGHTCTRL}
ALT = {e.KEY_LEFTALT, e.KEY_RIGHTALT}
WATCHED = CTRL | ALT | {e.KEY_S}
UNIT = 'decxin-recorder.service'


class Shortcut:
    """Keep only the shortcut's currently held keys; discard all other input."""
    def __init__(self, active=()):
        self.pressed = set(active) & WATCHED

    def update(self, code, value):
        if code not in WATCHED:
            return False
        was_down = code in self.pressed
        if value == 0:
            self.pressed.discard(code)
        elif value in (1, 2):
            self.pressed.add(code)
        return (code == e.KEY_S and value == 1 and not was_down
                and bool(self.pressed & CTRL) and bool(self.pressed & ALT))


def keyboard(device):
    keys = set(device.capabilities().get(e.EV_KEY, ()))
    return e.KEY_S in keys and bool(keys & CTRL) and bool(keys & ALT)


def saved_feedback(device):
    try:
        if e.LED_CAPSL not in device.capabilities().get(e.EV_LED, ()):
            return
        original = int(e.LED_CAPSL in device.leds())
        try:
            for _ in range(3):
                device.set_led(e.LED_CAPSL, 1 - original)
                time.sleep(0.2)
                device.set_led(e.LED_CAPSL, original)
                time.sleep(0.2)
        finally:
            device.set_led(e.LED_CAPSL, original)
    except OSError as error:
        print(f'Recording stopped; keyboard LED feedback unavailable: {error}', flush=True)


def stop_recorder(device):
    print('Ctrl+Alt+S: stopping boot recording and finalizing the bag.', flush=True)
    try:
        subprocess.run(['/usr/bin/systemctl', 'stop', UNIT], check=True,
                       capture_output=True, text=True, timeout=115)
        result = subprocess.check_output(['/usr/bin/systemctl', 'show', UNIT,
            '-p', 'Result', '--value'], text=True, timeout=5).strip()
        if result != 'success':
            print(f'Recorder stopped with result={result}; inspect recording logs. No saved confirmation.', flush=True)
            return
    except (subprocess.SubprocessError, OSError) as error:
        print(f'ERROR: unable to confirm recorder stopped: {error}', flush=True)
        return
    print('Recording stopped and cleanup completed. Boot recording remains enabled.', flush=True)
    saved_feedback(device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='List compatible keyboards, then exit')
    args = parser.parse_args()
    selector = selectors.DefaultSelector()
    devices = {}

    def remove(path):
        device, _ = devices.pop(path)
        selector.unregister(device)
        device.close()

    def refresh():
        paths = set(list_devices())
        for path in list(devices):
            if path not in paths:
                remove(path)
        for path in paths - devices.keys():
            device = None
            try:
                device = InputDevice(path)
                if not keyboard(device):
                    device.close()
                    continue
                shortcut = Shortcut(device.active_keys())
                devices[path] = (device, shortcut)
                selector.register(device, selectors.EVENT_READ)
                print(f'Listening for Ctrl+Alt+S on {device.name!r} ({path}).', flush=True)
            except OSError:
                if device is not None:
                    device.close()

    print('Keyboard stop shortcut ready: Ctrl+Alt+S. Saved confirmation: 3 Caps Lock LED flashes.', flush=True)
    try:
        next_scan = 0
        while True:
            if time.monotonic() >= next_scan:
                refresh()
                next_scan = time.monotonic() + 2
                if args.check:
                    if not devices:
                        print('No compatible keyboard connected; the service waits for hotplug.', flush=True)
                    return
            for key, _ in selector.select(timeout=1):
                device = key.fileobj
                shortcut = devices[device.path][1]
                try:
                    for event in device.read():
                        if event.type == e.EV_SYN and event.code == e.SYN_DROPPED:
                            shortcut.pressed = set(device.active_keys()) & WATCHED
                        elif event.type == e.EV_KEY and shortcut.update(event.code, event.value):
                            stop_recorder(device)
                except BlockingIOError:
                    pass
                except OSError:
                    remove(device.path)
    finally:
        for path in list(devices):
            remove(path)
        selector.close()


if __name__ == '__main__':
    main()
