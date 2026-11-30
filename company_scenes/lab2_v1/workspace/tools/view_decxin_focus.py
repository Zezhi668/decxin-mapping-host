#!/usr/bin/env python3
"""Live stereo focus dialogue; calibration recording is blocked while it is open."""
import argparse
from collections import deque
import json
import os
from pathlib import Path
import signal
import time
import tkinter as tk

import cv2
import numpy as np
from PIL import Image as PILImage, ImageTk
import rclpy
from rclpy.signals import SignalHandlerOptions
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from cv_bridge import CvBridge

from prepare_decxin_aprilgrid import atomic_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session', type=Path, required=True)
    args = parser.parse_args()
    session = args.session.expanduser().resolve()
    status_path = session / 'preview_status.json'
    if status_path.exists():
        status = json.loads(status_path.read_text())
        if status.get('recording_stage') is not None and time.time() - status.get('timestamp_unix', 0) < 5:
            raise SystemExit('Finish the active recording before opening the focus dialogue.')
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    rclpy.init(args=[], signal_handler_options=SignalHandlerOptions.NO)
    node = rclpy.create_node('decxin_live_stereo_focus')
    bridge = CvBridge()
    latest = {'left': None, 'right': None}
    receipts = {'left': deque(maxlen=60), 'right': deque(maxlen=60)}
    counts = {'left': 0, 'right': 0}
    def receive(side, message):
        latest[side] = message
        receipts[side].append(time.monotonic())
        counts[side] += 1
    qos = QoSProfile(depth=2, reliability=ReliabilityPolicy.RELIABLE)
    subscriptions = [node.create_subscription(Image, f'/decxin/{side}/image_raw',
        lambda message, s=side: receive(s, message), qos) for side in ['left', 'right']]
    root = tk.Tk()
    root.title('DECXIN live stereo — adjust LEFT and RIGHT lens focus')
    root.geometry('1320x640+300+410')
    root.resizable(False, False)
    root.attributes('-topmost', True)
    root.configure(bg='#eeeeee')
    tk.Label(root, text='FOCUS ONLY — keep the rig still. Adjust each lens in small increments until its image is sharp.',
             font=('Sans', 13), bg='#eeeeee').pack(pady=(8, 4))
    panels = tk.Frame(root, bg='#eeeeee'); panels.pack()
    picture_labels, statistics = {}, {}
    for col, side in enumerate(['left', 'right']):
        frame = tk.Frame(panels, bg='#eeeeee'); frame.grid(row=0, column=col, padx=5)
        tk.Label(frame, text=side.upper() + ' CAMERA', font=('Sans', 14, 'bold'), bg='#eeeeee').pack()
        picture = tk.Label(frame, text='Waiting for live camera...', bg='#222222', fg='white')
        picture.pack()
        picture_labels[side] = picture
        statistics[side] = tk.Label(frame, text='', font=('Sans', 11), bg='#eeeeee')
        statistics[side].pack()
    tk.Label(root, text='Escape / Close returns to the AprilGrid. Recording is disabled while this preview is open.',
             font=('Sans', 12), bg='#eeeeee').pack(pady=5)
    photos = {}
    last_frames = {'left': 0., 'right': 0.}
    last_update = 0.
    closed = False
    def close(*_):
        nonlocal closed
        if closed:
            return
        closed = True
        atomic_json(session / 'focus_mode.json', {'active': False, 'pid': os.getpid(), 'timestamp_unix': time.time()})
        root.destroy()
    root.protocol('WM_DELETE_WINDOW', close)
    root.bind('<Escape>', close)
    signal.signal(signal.SIGINT, lambda *_: root.after(0, close))
    signal.signal(signal.SIGTERM, lambda *_: root.after(0, close))
    def tick():
        nonlocal last_update
        if closed:
            return
        for _ in range(8):
            rclpy.spin_once(node, timeout_sec=0)
        now = time.monotonic()
        for side in ['left', 'right']:
            message = latest[side]
            if message is None:
                continue
            latest[side] = None
            gray = bridge.imgmsg_to_cv2(message, desired_encoding='mono8')
            if gray.shape != (512, 640):
                statistics[side].configure(text=f'Unexpected image size {gray.shape}; no calibration has started.')
                continue
            photos[side] = ImageTk.PhotoImage(PILImage.fromarray(gray))
            picture_labels[side].configure(image=photos[side], text='')
            last_frames[side] = now
            recent = receipts[side]
            hz = (len(recent)-1)/(recent[-1]-recent[0]) if len(recent)>1 else 0.
            sharpness = float(cv2.Laplacian(gray[96:416, 96:544], cv2.CV_64F).var())
            statistics[side].configure(text=f'Live {hz:.1f} Hz | sharpness indicator {sharpness:.1f} (compare at the same pose)')
        if now-last_update>.5:
            last_update=now
            atomic_json(session / 'focus_mode.json', {'active': True, 'pid': os.getpid(), 'timestamp_unix': time.time()})
            atomic_json(session / 'focus_viewer_state.json', {
                'pid': os.getpid(), 'left_frames': counts['left'], 'right_frames': counts['right'],
                'left_last_frame_age_s': now-last_frames['left'], 'right_last_frame_age_s': now-last_frames['right'],
                'window_pixels': [root.winfo_width(), root.winfo_height()], 'timestamp_unix': time.time()})
        root.after(40, tick)
    atomic_json(session / 'focus_mode.json', {'active': True, 'pid': os.getpid(), 'timestamp_unix': time.time()})
    root.after(100, tick)
    root.after(700, root.focus_force)
    try:
        root.mainloop()
    finally:
        atomic_json(session / 'focus_mode.json', {'active': False, 'pid': os.getpid(), 'timestamp_unix': time.time()})
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
