#!/usr/bin/env python3
"""LAN browser inspection of native-coordinate Gaussian geometry and recorded poses.

Uses Viser's existing WebGL Gaussian renderer. This is an offline inspector;
the camera slider displays recorded poses and does not claim live localization.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy.spatial.transform import Rotation


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def load_scene(root, local_frame=None):
    from plyfile import PlyData
    if (root/'reference_bundle.json').exists():
        manifest = json.loads((root/'reference_bundle.json').read_text())
        atlas = manifest['bundle_id']
        native_frame = manifest['native_frame']
        ply = root/'gaussian/point_cloud.ply'
        for name in ('gaussian/point_cloud.ply', 'poses/keyframes.txt'):
            if sha256(root/name) != manifest['artifacts'][name]['sha256']:
                raise ValueError('Reference artifact hash mismatch: '+name)
        trajectory = np.loadtxt(root/'poses/keyframes.txt')
        xyz, rotation = trajectory[:, 1:4], Rotation.from_quat(trajectory[:, 4:8]).as_matrix()
    else:
        selection = json.loads((root/'Selection.json').read_text())
        atlas, native_frame = selection['atlas_sha256'], selection['native_frame']
        ply = root/'point_cloud.ply'
        review = json.loads((root/'Review.json').read_text())
        if (not review['pose_frame_consistent'] or sha256(ply) != review['model']['sha256']
                or sha256(root/'InputKeyFrameTrajectory.txt') != selection['trajectory_sha256']
                or review['frame_verification']['atlas_sha256'] != atlas):
            raise ValueError('Map, camera trajectory or reference review mismatch')
        poses = np.asarray([f['Twc_cv'] for f in selection['frames']])
        xyz, rotation = poses[:, :3, 3], poses[:, :3, :3]
    transform = np.eye(4)
    if local_frame:
        frame = json.loads(local_frame.read_text())
        expected = atlas+':'+native_frame.removeprefix('reference_map_').replace('_', ':')
        if frame['map_id'] != expected:
            raise ValueError('Manual frame belongs to another atlas or map generation')
        transform = np.asarray(frame['T_local_native_map'], dtype=float)
        np.testing.assert_allclose(transform[3], [0, 0, 0, 1], atol=1e-8)
        np.testing.assert_allclose(transform[:3, :3] @ transform[:3, :3].T, np.eye(3), atol=1e-6)
        if np.linalg.det(transform[:3, :3]) < .999:
            raise ValueError('Manual frame must be a right-handed rigid transform')
        native_frame = frame['frame_id']
    v = PlyData.read(ply)['vertex'].data
    centers = np.stack([v[n] for n in ('x', 'y', 'z')], -1)
    scales = np.exp(np.stack([v['scale_'+str(i)] for i in range(3)], -1))
    q = np.stack([v['rot_'+str(i)] for i in range(4)], -1)
    R = Rotation.from_quat(q[:, [1, 2, 3, 0]]).as_matrix()
    R = transform[:3, :3][None] @ R
    scaled = R*scales[:, None, :]
    covariance = scaled @ scaled.transpose(0, 2, 1)
    centers = centers @ transform[:3, :3].T + transform[:3, 3]
    xyz = xyz @ transform[:3, :3].T + transform[:3, 3]
    rotation = transform[:3, :3][None] @ rotation
    rgb = np.clip(.5+.28209479177387814*np.stack([v['f_dc_'+str(i)] for i in range(3)], -1), 0, 1)
    opacity = 1/(1+np.exp(-np.clip(v['opacity'][:, None], -80, 80)))
    if not all(np.isfinite(a).all() for a in (centers, covariance, rgb, opacity, xyz, rotation)):
        raise ValueError('Nonfinite Gaussian or pose data')
    splats = dict(centers=centers.astype(np.float32), covariances=covariance.astype(np.float32),
                  rgbs=rgb.astype(np.float32), opacities=opacity.astype(np.float32))
    return splats, xyz, rotation, native_frame, atlas


def main():
    import viser
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('reference', type=Path, help='Completed offline model directory or packaged reference bundle')
    p.add_argument('--local-frame', type=Path)
    p.add_argument('--host', default='127.0.0.1')
    p.add_argument('--port', type=int, default=8088)
    a = p.parse_args()
    splats, xyz, rotation, frame, atlas = load_scene(a.reference.resolve(), a.local_frame)
    server = viser.ViserServer(host=a.host, port=a.port)
    server.scene.set_up_direction('+z')
    server.scene.add_frame('/origin', axes_length=.4, axes_radius=.008)
    scene = server.scene.add_gaussian_splats('/map', **splats)
    segments = np.stack([xyz[:-1], xyz[1:]], axis=1).astype(np.float32)
    path = server.scene.add_line_segments('/recorded_path', points=segments, colors=(30, 220, 110), line_width=2.)
    wxyz = Rotation.from_matrix(rotation).as_quat()[:, [3, 0, 1, 2]]
    camera = server.scene.add_camera_frustum('/recorded_camera', fov=1.09, aspect=1.25,
                scale=.2, wxyz=wxyz[0], position=xyz[0], color=(255, 180, 20), visible=False)
    server.gui.add_markdown('**Recorded reference inspection**\n\nFrame: `'+frame+'`\n\nAtlas: `'+atlas[:16]+'`\n\n'
                f'Gaussians: {len(splats["centers"]):,}; recorded cameras: {len(xyz):,}.\n\n'
                'The camera slider shows recorded poses. Live localization is not connected. '
                'This browser preview uses DC colors; the exported PLY retains all SH coefficients.')
    index = server.gui.add_slider('Recorded camera index', min=0, max=len(xyz)-1, step=1, initial_value=0)
    show_map = server.gui.add_checkbox('Show Gaussian map', initial_value=True)
    show_path = server.gui.add_checkbox('Show recorded path', initial_value=True)
    show_camera = server.gui.add_checkbox('Show recorded camera', initial_value=False)
    recorded_view = server.gui.add_button('View from recorded camera')
    overview = server.gui.add_button('Overview')

    def follow_recorded(client):
        i = index.value
        client.camera.fov = 1.09
        client.camera.position = xyz[i]
        client.camera.look_at = xyz[i]+rotation[i, :, 2]
        client.camera.up_direction = -rotation[i, :, 1]

    @recorded_view.on_click
    def set_recorded(event):
        follow_recorded(event.client)

    @overview.on_click
    def set_overview(event):
        center = np.median(xyz, axis=0)
        event.client.camera.position = center+np.array([4., -4., 3.])
        event.client.camera.look_at = center
        event.client.camera.up_direction = (0., 0., 1.)

    @index.on_update
    def move(_):
        with server.atomic():
            camera.position = xyz[index.value]
            camera.wxyz = wxyz[index.value]

    @show_map.on_update
    def toggle_map(_):
        scene.visible = show_map.value

    @show_path.on_update
    def toggle_path(_):
        path.visible = show_path.value

    @show_camera.on_update
    def toggle_camera(_):
        camera.visible = show_camera.value

    @server.on_client_connect
    def connect(client):
        follow_recorded(client)

    print(json.dumps({'port': a.port, 'frame': frame, 'atlas_sha256': atlas,
                      'gaussians': len(splats['centers']), 'recorded_cameras': len(xyz),
                      'live_localization_connected': False}), flush=True)
    while True:
        time.sleep(1)


if __name__ == '__main__':
    main()
