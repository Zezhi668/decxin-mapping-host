#!/usr/bin/env python3
"""Generate and display a pixel-exact Kalibr AprilGrid on the calibration monitor."""
import argparse
import ast
import base64
import hashlib
import json
import os
from pathlib import Path
import re
import time

import cv2
import numpy as np

from generate_decxin_aprilgrid import marker, detect, detector_parameters

WIDTH, HEIGHT = 1920, 1080
COLS, ROWS, SIDE, GAP, BORDER = 5, 3, 160, 64, 2


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def ruler_pixels():
    """Return the native-pixel distance between the displayed ruler ticks."""
    return min(1000, WIDTH - 100)


def make_target(output, width_mm, height_mm, verified, ruler_mm=None, tag_mm=None):
    source = output / 'sources/kalibr_create_target_pdf.py'
    codes = (ast.literal_eval(re.search(r't36h11\s*=\s*(\[[^\]]+\])', source.read_text()).group(1))
             if source.exists() else None)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    board_width = COLS * SIDE + (COLS - 1) * GAP
    board_height = ROWS * SIDE + (ROWS - 1) * GAP
    x0 = (WIDTH - board_width) // 2
    # Reserve space for capture controls and the physical ruler, including the
    # symmetric squares beyond the outermost tag edges.
    y0 = 140 + (HEIGHT - 250 - board_height - 2*GAP)//2 + GAP
    image = np.full((HEIGHT, WIDTH), 255, np.uint8)
    boxes = {}
    for row in range(ROWS):
        for col in range(COLS):
            tag = row * COLS + col
            # Match Kalibr's official generator: IDs increase from bottom left,
            # two black border cells, and its default rotation=2.
            cell = marker(dictionary, tag)
            if codes is not None:
                bits = np.rot90(np.array([
                    [255 if codes[tag] & (1 << (r * 6 + c)) else 0 for c in range(6)]
                    for r in range(6)], dtype=np.uint8), 2)
                if not np.array_equal(cell[BORDER:BORDER+6, BORDER:BORDER+6], bits):
                    raise ValueError(f'Official Kalibr/OpenCV code disagreement for tag {tag}')
            x, y = x0 + col * (SIDE + GAP), y0 + (ROWS - 1 - row) * (SIDE + GAP)
            image[y:y+SIDE, x:x+SIDE] = cv2.resize(cell, (SIDE, SIDE), interpolation=cv2.INTER_NEAREST)
            # Official Kalibr symmetric corner squares, outside the tag edges.
            for cx, cy in [(x-GAP, y-GAP), (x+SIDE, y-GAP), (x+SIDE, y+SIDE), (x-GAP, y+SIDE)]:
                image[cy:cy+GAP, cx:cx+GAP] = 0
            boxes[str(tag)] = [x, y, SIDE, SIDE]
    parameters = detector_parameters(BORDER)
    _, ids, _ = detect(image, dictionary, parameters)
    detected = sorted(int(i) for i in ids.flatten()) if ids is not None else []
    if detected != list(range(COLS * ROWS)):
        raise ValueError(f'Target verification failed: detected {detected}')
    cv2.imwrite(str(output / 'aprilgrid_native.png'), image)
    tag_size_mm = tag_mm if tag_mm is not None else SIDE * width_mm / WIDTH
    tag_size = tag_size_mm / 1000
    metadata = {
        'screen_pixels': [WIDTH, HEIGHT], 'screen_size_mm': [width_mm, height_mm],
        'screen_size_basis': 'Measured panel dimensions' if verified else 'Estimated panel dimensions',
        'physical_size_verified': verified, 'physical_pixels_assumed_square': True,
        'physical_aspect_deviation_percent': 100 * ((width_mm / WIDTH) / (height_mm / HEIGHT) - 1),
        'family': 'tag36h11', 'black_border_bits': BORDER, 'tag_columns': COLS,
        'tag_rows': ROWS, 'tag_pixels': SIDE, 'gap_pixels': GAP, 'tag_spacing_ratio': GAP / SIDE,
        'tag_size_m': tag_size, 'tag_size_mm': tag_size_mm,
        'tag_size_basis': 'Screen width; square physical pixels assumed',
        'id_order': '0 at bottom left; increasing left-to-right, then upwards',
        'tag_pixel_rectangles': boxes, 'verified_detected_ids': detected,
        'official_generator_sha256': hashlib.sha256(source.read_bytes()).hexdigest() if source.exists() else None,
        'official_generator_url': 'https://github.com/ethz-asl/kalibr/blob/master/aslam_offline_calibration/kalibr/python/kalibr_create_target_pdf',
        'pixel_image_sha256': hashlib.sha256((output / 'aprilgrid_native.png').read_bytes()).hexdigest(),
        'rendering': 'Native pixels, no image scaling; fullscreen dimensions checked at runtime',
        'calibration_status': 'Measured scale' if verified else 'PROVISIONAL scale; remeasure before final metric validation',
    }
    if ruler_mm is not None:
        metadata.update(
            screen_size_basis='Inferred from measured horizontal ruler; square physical pixels assumed',
            measurement_source='Physically measured displayed horizontal ruler between ticks',
            ruler_length_pixels=ruler_pixels(), ruler_length_mm=ruler_mm,
            tag_size_basis='Measured horizontal ruler; tag pixels / ruler pixels × measured ruler length',
        )
    if tag_mm is not None:
        metadata.update(
            screen_size_basis='Inferred from measured outer black tag side; square physical pixels assumed',
            measurement_source='Physically measured displayed outer black tag side, including black border',
            measured_tag_side_mm=tag_mm,
            tag_size_basis='Directly measured outer black tag side, including black border',
        )
    atomic_json(output / 'target.json', metadata)
    if tag_mm is not None:
        comment = (f'# Directly measured outer black tag side, including black border: {tag_mm:g} mm.\n'
                   '# Panel dimensions inferred; square physical pixels assumed.\n')
    elif ruler_mm is not None:
        comment = (f'# Measured horizontal ruler: {ruler_mm:g} mm over {ruler_pixels()} display pixels.\n'
                   '# Panel dimensions inferred; square physical pixels assumed.\n')
    else:
        comment = '# Measured screen size.\n' if verified else '# PROVISIONAL screen size; metric scale has NOT been measured.\n'
    (output / 'aprilgrid.yaml').write_text(
        comment + "target_type: 'aprilgrid'\n" + f'tagCols: {COLS}\ntagRows: {ROWS}\n'
        + f'tagSize: {tag_size:.12f}\ntagSpacing: {GAP / SIDE:.12f}\n'
        + '# Kalibr standard two-cell black border; IDs start at bottom left.\n')
    return metadata


class StereoMonitor:
    """Live status in unused target margin, with recording-safe previews."""

    def __init__(self, tk, root, canvas, output, metadata):
        self.tk, self.root, self.output = tk, root, output
        self.hidden, self.pending_request = True, None
        self.recording, self.manual_hidden = False, False
        self.photos = {}
        black_left = min(box[0] for box in metadata['tag_pixel_rectangles'].values()) - metadata['gap_pixels']
        panel_width = min(330, black_left - 24)
        if panel_width < 260 or HEIGHT < 1000:
            raise ValueError('Insufficient unused left margin for the monitor; target pixels will not be moved or scaled')
        panel = tk.Frame(canvas, width=panel_width, height=min(1080, HEIGHT-290),
                         bg='#eef2f5', bd=1, relief='solid')
        panel.pack_propagate(False)
        self.window = canvas.create_window(12, 170, window=panel, anchor='nw')
        self.preview_width = panel_width - 24
        self.preview_height = int(self.preview_width * .8)
        def label(text='', **kwargs):
            widget = tk.Label(panel, text=text, bg='#eef2f5', fg='#243746',
                              font=('Sans', 12), wraplength=panel_width-20, **kwargs)
            widget.pack(fill='x', padx=8, pady=4)
            return widget
        header = label('CALIBRATION MONITOR')
        header.configure(font=('Sans', 14, 'bold'))
        self.connection = label('Waiting for controller status')
        self.counts = label('Tags: left — / right —')
        self.rates = label('Camera and IMU rates pending')
        self.previews = {}
        for side in ('left', 'right'):
            label(side.upper() + ' CAMERA')
            holder = tk.Frame(panel, width=self.preview_width, height=self.preview_height, bg='#202a32')
            holder.pack(padx=10, pady=3)
            holder.pack_propagate(False)
            preview = tk.Label(holder, text='Waiting for fresh camera data', bg='#202a32', fg='white',
                               wraplength=self.preview_width-20, font=('Sans', 12))
            preview.pack(fill='both', expand=True)
            self.previews[side] = preview
        self.progress = label('No recording active', justify='left')
        row = tk.Frame(panel, bg='#eef2f5')
        row.pack(fill='x', padx=8, pady=8)
        for text, stage in [('P: still', 'stationary'), ('S: stereo', 'stereo'), ('I: IMU', 'inertial')]:
            tk.Button(row, text=text, command=lambda value=stage: self.request(value),
                      font=('Sans', 11)).pack(side='left', expand=True, fill='x', padx=1)
        tk.Button(panel, text='Q: stop recording', command=lambda: self.request('stop'),
                  font=('Sans', 12)).pack(fill='x', padx=10, pady=4)
        self.toggle = tk.Button(panel, text='Hide previews', command=self.toggle_previews, font=('Sans', 11))
        self.toggle.pack(fill='x', padx=10, pady=4)
        label('Previews pause before recording. Keep the screen fixed throughout.')
        self.heartbeat()

    def heartbeat(self, active=True):
        atomic_json(self.output / 'monitor_state.json', {
            'active': active, 'images_hidden': self.hidden if active else True,
            'timestamp_unix': time.time(), 'pid': os.getpid(),
            'pending_request_unix': self.pending_request})

    def hide_images(self, message='Previews paused for recording'):
        for preview in self.previews.values():
            preview.configure(image='', text=message)
        self.photos.clear()
        self.hidden = True
        # Flush removal to the display before telling the capture controller it
        # can record. A preview can itself contain recognizable AprilTags.
        self.root.update_idletasks()
        self.heartbeat()

    def request(self, stage):
        requested = time.time()
        if stage in ('stationary', 'stereo', 'inertial'):
            self.pending_request = requested
            self.hide_images('Starting capture; previews paused')
        atomic_json(self.output / 'capture_request.json', {'stage': stage, 'requested_unix': requested})

    def toggle_previews(self):
        self.manual_hidden = not self.manual_hidden
        self.toggle.configure(text='Show previews' if self.manual_hidden else 'Hide previews')
        if self.manual_hidden:
            self.hide_images('Previews hidden')

    def refresh(self, feedback):
        fresh = time.time() - feedback.get('timestamp_unix', 0) < 3
        self.recording = feedback.get('recording_stage') is not None
        if self.pending_request is not None:
            acknowledged = (feedback.get('timestamp_unix', 0) > self.pending_request
                            and feedback.get('last_request_unix', 0) >= self.pending_request)
            if fresh and acknowledged and not self.recording:
                self.pending_request = None
        self.connection.configure(text='Controller live' if fresh else 'Controller status stale / disconnected',
                                  fg='#166534' if fresh else '#a33420')
        tags = feedback.get('exact_pair_tag_counts', ['—', '—'])
        if len(tags) >= 2:
            self.counts.configure(text=f'Tags: left {tags[0]}/15 | right {tags[1]}/15')
        rates = feedback.get('camera_hz', [0, 0])
        if len(rates) >= 2:
            self.rates.configure(text=f'L {rates[0]:.1f} Hz | R {rates[1]:.1f} Hz\nIMU {feedback.get("imu_hz", 0):.1f} Hz')
        self.progress.configure(text=feedback.get('message', 'Waiting for capture controller'))
        if not fresh or self.recording or self.pending_request is not None or self.manual_hidden:
            message = ('Controller disconnected; previews paused' if not fresh else
                       'RECORDING: previews paused' if self.recording else
                       'Waiting for capture acknowledgement' if self.pending_request is not None else 'Previews hidden')
            self.hide_images(message)
        else:
            # Advertise visible images before displaying them so an external
            # terminal start cannot race the safety gate.
            self.hidden = False
            self.heartbeat()
            for side, preview in self.previews.items():
                try:
                    path = self.output / f'latest_{side}_detections.png'
                    if time.time() - path.stat().st_mtime > 3:
                        preview.configure(image='', text='Camera frame stale / disconnected')
                        self.photos.pop(side, None)
                        continue
                    raw = np.frombuffer(path.read_bytes(), np.uint8)
                    frame = cv2.imdecode(raw, cv2.IMREAD_COLOR)
                    if frame is None:
                        continue
                    scale = min(self.preview_width/frame.shape[1], self.preview_height/frame.shape[0])
                    frame = cv2.resize(frame, (int(frame.shape[1]*scale), int(frame.shape[0]*scale)),
                                       interpolation=cv2.INTER_AREA)
                    ok, encoded = cv2.imencode('.png', frame)
                    if ok:
                        photo = self.tk.PhotoImage(data=base64.b64encode(encoded).decode('ascii'))
                        self.photos[side] = photo
                        preview.configure(image=photo, text='')
                except (OSError, ValueError, cv2.error):
                    pass
        self.heartbeat()


def show(output, metadata, origin=(0, 0), monitor=False):
    import tkinter as tk
    root = tk.Tk()
    root.title('DECXIN AprilGrid calibration target — native pixels')
    # An exact borderless window also works on a non-primary monitor. Desktop
    # fullscreen placement can silently move the target to the primary monitor.
    root.overrideredirect(True)
    root.geometry(f'{WIDTH}x{HEIGHT}{origin[0]:+d}{origin[1]:+d}')
    canvas = tk.Canvas(root, width=WIDTH, height=HEIGHT, highlightthickness=0, bd=0, bg='white')
    canvas.pack(fill='both', expand=True)
    photo = tk.PhotoImage(file=str(output / 'aprilgrid_native.png'))
    canvas.create_image(0, 0, image=photo, anchor='nw')
    title = canvas.create_text(WIDTH // 2, 28, text='', font=('Sans', 16), fill='#222222')
    status = canvas.create_text(WIDTH // 2, 66, text='Camera preview is being prepared.', font=('Sans', 14), fill='#333333')
    ruler = ruler_pixels()
    ruler_left = (WIDTH-ruler)//2
    canvas.create_line(ruler_left, HEIGHT-72, ruler_left+ruler, HEIGHT-72, fill='#888888')
    for x in [ruler_left, ruler_left+ruler]:
        canvas.create_line(x, HEIGHT-82, x, HEIGHT-62, fill='#555555', width=2)
    canvas.create_text(WIDTH // 2, HEIGHT-47, text=f'Ruler reference: {ruler} display pixels between ticks. Escape closes the target.', font=('Sans', 12), fill='#555555')
    canvas.create_text(WIDTH // 2, 105, text='P: 15 s stationary check    S: 90 s stereo views    I: 90 s camera + IMU motion    Q: stop capture', font=('Sans', 13), fill='#333333')
    live_monitor = StereoMonitor(tk, root, canvas, output, metadata) if monitor else None
    def request(stage):
        if live_monitor:
            live_monitor.request(stage)
        else:
            atomic_json(output / 'capture_request.json', {'stage': stage, 'requested_unix': time.time()})
    for key, stage in [('p', 'stationary'), ('s', 'stereo'), ('i', 'inertial'), ('q', 'stop')]:
        root.bind(f'<KeyPress-{key}>', lambda _, value=stage: request(value))
        root.bind(f'<KeyPress-{key.upper()}>', lambda _, value=stage: request(value))
    def close():
        if live_monitor:
            live_monitor.hide_images('Monitor closed')
            live_monitor.heartbeat(active=False)
        root.destroy()
    root.bind('<Escape>', lambda _: close())
    root.protocol('WM_DELETE_WINDOW', close)
    root.update_idletasks()
    root.after(1000, root.focus_force)
    focus_was_active = False
    def refresh():
        nonlocal focus_was_active
        try:
            focus = json.loads((output / 'focus_mode.json').read_text())
            focus_active = focus.get('active', False) and time.time() - focus.get('timestamp_unix', 0) < 5
            if focus_was_active and not focus_active:
                root.lift()
                root.focus_force()
            focus_was_active = focus_active
        except (OSError, ValueError):
            pass
        try:
            current = json.loads((output / 'target.json').read_text())
        except (OSError, ValueError):
            current = metadata
        label = 'MEASURED' if current['physical_size_verified'] else 'PROVISIONAL SIZE'
        canvas.itemconfigure(title, text=f"AprilGrid 36h11 | {COLS} x {ROWS} | {label} | tag {current['tag_size_m']*1000:.2f} mm")
        feedback = {}
        try:
            feedback = json.loads((output / 'preview_status.json').read_text())
            canvas.itemconfigure(status, text=feedback['message'])
        except (OSError, ValueError, KeyError):
            pass
        if live_monitor:
            live_monitor.refresh(feedback)
        actual = [root.winfo_width(), root.winfo_height()]
        actual_origin = [root.winfo_x(), root.winfo_y()]
        atomic_json(output / 'display_state.json', {
            'pid': os.getpid(), 'window_pixels': actual, 'target_pixels': [WIDTH, HEIGHT],
            'native_size_verified': actual == [WIDTH, HEIGHT] and actual_origin == list(origin),
            'fullscreen_requested': True, 'target_scaled': False,
            'origin_pixels': actual_origin, 'expected_origin_pixels': list(origin),
            'timestamp_unix': time.time()})
        root.after(500, refresh)
    root.after(1500, refresh)
    root.mainloop()


def main():
    global WIDTH, HEIGHT, SIDE, GAP, COLS, ROWS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    measurement = parser.add_mutually_exclusive_group()
    measurement.add_argument('--screen-mm', type=float, nargs=2, metavar=('WIDTH', 'HEIGHT'),
                             help='Illuminated panel dimensions in millimetres (default estimate: 345 195)')
    measurement.add_argument('--ruler-mm', type=float,
                             help='Physically measured length between the displayed horizontal ruler ticks; verifies scale')
    measurement.add_argument('--tag-mm', type=float,
                             help='Physically measured outer black tag side, including black border; verifies scale')
    parser.add_argument('--measured', action='store_true', help='Only use after physically measuring the panel')
    parser.add_argument('--display', action='store_true')
    parser.add_argument('--display-existing', action='store_true',
                        help='Display existing PNG/target.json without changing measured dimensions or target files')
    parser.add_argument('--monitor', action='store_true',
                        help='Show live stereo previews and capture controls in the unused left margin')
    parser.add_argument('--screen-pixels', type=int, nargs=2, default=[1920, 1080], metavar=('WIDTH', 'HEIGHT'))
    parser.add_argument('--screen-origin', '--screen-offset', type=int, nargs=2, default=[0, 0], metavar=('X', 'Y'),
                        help='Native desktop position of the target monitor, from xrandr')
    args = parser.parse_args()
    output = args.output.expanduser().resolve()
    if args.display_existing:
        metadata = json.loads((output/'target.json').read_text())
        WIDTH, HEIGHT = metadata['screen_pixels']
        COLS, ROWS = metadata['tag_columns'], metadata['tag_rows']
        SIDE, GAP = metadata['tag_pixels'], metadata['gap_pixels']
        expected = metadata.get('pixel_image_sha256')
        if expected and hashlib.sha256((output/'aprilgrid_native.png').read_bytes()).hexdigest() != expected:
            parser.error('Existing target PNG does not match target.json hash')
        try:
            show(output, metadata, args.screen_origin, monitor=args.monitor)
        except ValueError as error:
            parser.error(str(error))
        return
    WIDTH, HEIGHT = args.screen_pixels
    if WIDTH < 800 or HEIGHT < 600:
        parser.error('Native screen must be at least 800x600')
    SIDE = int(min((WIDTH-120)/(COLS+(COLS+1)*.4), (HEIGHT-250)/(ROWS+(ROWS+1)*.4))//10)*10
    GAP = int(SIDE*.4)
    if args.tag_mm is not None:
        if not np.isfinite(args.tag_mm) or args.tag_mm <= 0:
            parser.error('Tag side must be positive finite millimetres')
        pixel_mm = args.tag_mm / SIDE
        screen_mm = [WIDTH * pixel_mm, HEIGHT * pixel_mm]
    elif args.ruler_mm is not None:
        if not np.isfinite(args.ruler_mm) or args.ruler_mm <= 0:
            parser.error('Ruler length must be positive finite millimetres')
        pixel_mm = args.ruler_mm / ruler_pixels()
        screen_mm = [WIDTH * pixel_mm, HEIGHT * pixel_mm]
    else:
        screen_mm = args.screen_mm if args.screen_mm is not None else [345, 195]
        if not all(np.isfinite(value) and value > 0 for value in screen_mm):
            parser.error('Screen dimensions must be positive finite millimetres')
    aspect_deviation = abs((screen_mm[0]/WIDTH)/(screen_mm[1]/HEIGHT)-1)
    if args.measured and aspect_deviation > .01:
        parser.error('Measured width/height imply non-square pixels (>1% difference); recheck active-panel measurements')
    output.mkdir(parents=True, exist_ok=True)
    metadata = make_target(output, *screen_mm,
                           args.measured or args.ruler_mm is not None or args.tag_mm is not None,
                           ruler_mm=args.ruler_mm, tag_mm=args.tag_mm)
    print(json.dumps({key: metadata[key] for key in ['screen_pixels', 'screen_size_mm', 'physical_size_verified', 'tag_size_m', 'verified_detected_ids']}, indent=2), flush=True)
    if args.display:
        try:
            show(output, metadata, args.screen_origin, monitor=args.monitor)
        except ValueError as error:
            parser.error(str(error))


if __name__ == '__main__':
    main()
