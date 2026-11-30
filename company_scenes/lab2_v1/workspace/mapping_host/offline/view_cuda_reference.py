#!/usr/bin/env python3
"""Stream the frozen native-frame Gaussian model using Nerfstudio's CUDA viewer."""
import argparse
import json
import os
from pathlib import Path
from threading import Lock
import time
from unittest.mock import patch

import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('reference', type=Path)
    p.add_argument('--host', choices=('127.0.0.1',), default='127.0.0.1')
    p.add_argument('--port', type=int, default=8088)
    a = p.parse_args()
    root, reference = Path(__file__).resolve().parent, a.reference.resolve()
    os.environ.setdefault('TORCHINDUCTOR_COMPILE_THREADS', '2')
    os.environ['LIBRARY_PATH'] = str(root/'lib')+':'+os.environ.get('LIBRARY_PATH', '')
    import torch
    import viser
    from plyfile import PlyData
    from scipy.spatial.transform import Rotation
    from nerfstudio.utils.eval_utils import eval_setup
    from nerfstudio.utils import writer
    import nerfstudio.viewer.viewer as viewer_module
    from train_offline import verify_parsed_cameras
    from prepare_dataset import sha256, save_json
    torch.set_num_threads(4)
    if (reference/'reference_bundle.json').exists():
        bundle = json.loads((reference/'reference_bundle.json').read_text())
        status = json.loads((reference/'reports/DenseRunStatus.json').read_text())
        ply, poses = reference/'gaussian/point_cloud.ply', reference/'poses/keyframes.txt'
        for name in ('gaussian/point_cloud.ply', 'poses/keyframes.txt'):
            if sha256(reference/name) != bundle['artifacts'][name]['sha256']:
                raise ValueError('Reference artifact mismatch: '+name)
        atlas, frame = bundle['bundle_id'], bundle['native_frame']
        if sha256(Path(status['config_path'])) != bundle['artifacts']['reports/GaussianConfig.yaml']['sha256']:
            raise ValueError('Training config changed after packaging')
    else:
        status = json.loads((reference/'RunStatus.json').read_text())
        report = json.loads((reference/'Review.json').read_text())
        selection = json.loads((reference/'Selection.json').read_text())
        ply, poses = reference/'point_cloud.ply', reference/'InputKeyFrameTrajectory.txt'
        if sha256(ply) != report['model']['sha256'] or sha256(poses) != selection['trajectory_sha256']:
            raise ValueError('Map or camera trajectory changed after review')
        atlas, frame = selection['atlas_sha256'], selection['native_frame']
    config, pipeline, checkpoint, step = eval_setup(Path(status['config_path']), test_mode='test')
    if pipeline.model.camera_optimizer.config.mode != 'off':
        raise ValueError('Camera optimization must remain disabled')
    error = verify_parsed_cameras(pipeline.datamanager, Path(status['dataset']))
    vertices = PlyData.read(ply)['vertex'].data
    expected_means = np.stack([vertices[n] for n in ('x', 'y', 'z')], -1)
    np.testing.assert_array_equal(pipeline.model.means.detach().cpu().numpy(), expected_means)
    del vertices, expected_means
    # Upstream uses a display-only 10x scale. Keep UI, recorded poses, model and
    # any future reference-frame overlays in the same native metric units.
    viewer_module.VISER_NERFSTUDIO_SCALE_RATIO = 1.0
    config.vis = 'viewer'
    config.viewer.websocket_host = '127.0.0.1'
    config.viewer.websocket_port = a.port
    config.viewer.make_share_url = False
    config.viewer.max_num_display_images = 16
    # The upstream hidden diagnostics cloud would transfer all Gaussian centers
    # to the browser. The actual Gaussian rendering stays on CUDA in this mode.
    original_point_cloud = viser.ViserServer.add_point_cloud
    def without_diagnostic_cloud(server, name, *args, **kwargs):
        if name == '/gaussian_splatting_initial_points':
            return None
        return original_point_cloud(server, name, *args, **kwargs)
    with patch.object(viser.ViserServer, 'add_point_cloud', without_diagnostic_cloud):
        viewer = viewer_module.Viewer(config.viewer, log_filename=root/'logs/cuda-viewer.log',
                    datapath=pipeline.datamanager.get_datapath(), pipeline=pipeline,
                    share=False, train_lock=Lock())
    config.logging.local_writer.enable = False
    writer.setup_local_writer(config.logging, max_iter=config.max_num_iterations, banner_messages=viewer.viewer_info)
    viewer.init_scene(pipeline.datamanager.train_dataset, 'completed', pipeline.datamanager.eval_dataset)
    viewer.pause_train.visible = False
    viewer.resume_train.visible = False
    viewer.control_panel._train_speed.set_hidden(True)
    viewer.control_panel._train_util.set_hidden(True)
    viewer.control_panel._max_res.value = 1024
    viewer.stats_markdown.content = viewer.make_stats_markdown(step=step, res='waiting for render')
    viewer.update_scene(step=step)
    data = np.loadtxt(poses)
    xyz, q = data[:, 1:4], data[:, [7, 4, 5, 6]]
    server = viewer.viser_server
    path_handle = server.add_spline_catmull_rom('/reference_camera_path', positions=xyz.astype(np.float32),
                   curve_type='catmullrom', tension=0., line_width=2., color=(30, 220, 100), segments=4*len(xyz))
    server.add_gui_markdown('**Recorded reference inspection**\n\nNative frame: `'+frame+'`\n\n'
                f'Gaussians: {len(pipeline.model.means):,}; recorded cameras: {len(xyz):,}.\n\n'
                'CUDA-rendered full SH colors. Camera controls show recorded poses; live UAV localization is not connected.')
    index = server.add_gui_slider('Recorded camera index', min=0, max=len(xyz)-1, step=1, initial_value=0)
    button = server.add_gui_button('View from recorded camera')
    show_path = server.add_gui_checkbox('Show recorded path', initial_value=True)
    @show_path.on_update
    def toggle_path(_):
        path_handle.visible = show_path.value
    def follow(client):
        i = int(index.value)
        with client.atomic():
            client.camera.position = xyz[i]
            client.camera.wxyz = q[i]
            client.camera.fov = 1.09
            client.camera.up_direction = -Rotation.from_quat(data[i, 4:8]).as_matrix()[:, 1]
        audit_camera(client)
    def audit_camera(client):
        i = int(index.value)
        expected = np.eye(4)[:3]
        expected[:3, :3] = Rotation.from_quat(data[i, 4:8]).as_matrix() @ np.diag([1., -1., -1.])
        expected[:, 3] = xyz[i]
        observed = viewer.get_camera_state(client).c2w.cpu().numpy()
        difference = float(np.max(np.abs(expected-observed)))
        save_json(root/'logs/CUDARecordedCameraReadback.json', {'recorded_index': i,
                  'max_pose_matrix_difference': difference, 'fov_rad': client.camera.fov,
                  'viewer_world_scale': 1., 'render_pose_matches_reference': difference < 2e-5,
                  'live_localization_connected': False})
    @button.on_click
    def move(event):
        follow(event.client)
    @server.on_client_connect
    def connect(client):
        follow(client)
        @client.camera.on_update
        def changed(_):
            audit_camera(client)
    save_json(root/'logs/CUDAInspectorValidation.json', {'renderer': 'CUDA / Nerfstudio',
              'native_frame': frame, 'atlas_sha256': atlas, 'checkpoint': str(checkpoint),
              'checkpoint_means_match_packaged_ply': True, 'max_camera_matrix_difference': error,
              'viewer_world_scale': 1., 'gaussians': len(pipeline.model.means), 'port': a.port,
              'bind': '127.0.0.1', 'live_localization_connected': False})
    while True:
        time.sleep(.1)


if __name__ == '__main__':
    main()
