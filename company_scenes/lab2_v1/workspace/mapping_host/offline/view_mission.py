#!/usr/bin/env python3
"""Colored point-cloud or Gaussian map, reference localization and shared mission.

The colored map is drawn directly by each browser, with selectable point detail.
Legacy Gaussian bundles use host rendering. Mission edits go to the authoritative
OPi localhost API through an SSH tunnel. No vehicle controller is commanded.
"""
import argparse
import json
from pathlib import Path
import threading
import time
from urllib.request import Request, urlopen
from urllib.error import HTTPError

import numpy as np

from prepare_dataset import sha256, save_json
from dense_frame import load_dense_registration, camera_in_dense_frame


class MissionClient:
    def __init__(self, url, token_file, identity):
        if not url.startswith('http://127.0.0.1:'):
            raise ValueError('Use a localhost SSH tunnel for the mission API')
        self.url, self.token, self.identity = url.rstrip('/'), Path(token_file).read_text().strip(), identity
        self.lock, self.state, self.error = threading.Lock(), None, 'Waiting for OPi mission service'
        self.received = -float('inf')

    def request(self, path, data=None):
        req = Request(self.url+path, data=json.dumps(data).encode() if data is not None else None,
            headers={'Authorization': 'Bearer '+self.token, 'Content-Type': 'application/json'})
        try:
            with urlopen(req, timeout=2) as response:
                state = json.load(response)
        except HTTPError as error:
            try:
                detail = json.load(error).get('error', str(error))
            except (ValueError, AttributeError):
                detail = str(error)
            raise ValueError(detail) from error
        if state['map_id'] != self.identity:
            raise ValueError('Ground map and OPi mission use different reference bundles')
        with self.lock:
            self.state, self.error, self.received = state, '', time.monotonic()
        return state

    def command(self, operation, **values):
        # Refresh first; the API still compares revision atomically across clients.
        state = self.request('/state')
        return self.request('/command', dict(operation=operation, map_id=state['map_id'],
            revision=state['revision'], **values))

    def poll(self):
        while True:
            try:
                self.request('/state')
            except Exception as e:
                with self.lock:
                    self.error = str(e)
            time.sleep(.2)

    def snapshot(self):
        with self.lock:
            fresh = not self.error and time.monotonic()-self.received < 1.
            return self.state, fresh, self.error


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('bundle', type=Path)
    p.add_argument('--port', type=int, default=8090)
    p.add_argument('--mission-url', default='http://127.0.0.1:18091')
    p.add_argument('--token-file', type=Path, required=True)
    p.add_argument('--max-resolution', type=int, default=960)
    p.add_argument('--fps', type=float, default=8.)
    a = p.parse_args()
    if not 256 <= a.max_resolution <= 1920 or not 1 <= a.fps <= 20:
        p.error('Require resolution 256..1920 and frame rate 1..20')
    bundle = a.bundle.resolve()
    manifest = json.loads((bundle/'reference_bundle.json').read_text())
    colored = manifest.get('representation') == 'colored_point_cloud'
    map_asset = 'dense/point_cloud.ply' if colored else 'gaussian/point_cloud.ply'
    for name in (map_asset, 'poses/keyframes.txt'):
        if sha256(bundle/name) != manifest['artifacts'][name]['sha256']:
            raise ValueError('Reference checksum mismatch: '+name)
    registration = load_dense_registration(bundle, manifest, map_asset)
    identity = f"{manifest['bundle_id']}:{manifest['map_id']}:{manifest['init_kf_id']}"
    api = MissionClient(a.mission_url, a.token_file, identity)
    threading.Thread(target=api.poll, daemon=True).start()
    import viser
    from scipy.spatial.transform import Rotation
    if not colored:
        import torch
        from gsplat import rasterization
        from review_offline import load_gaussians
        torch.set_num_threads(4)
        model = load_gaussians(bundle/map_asset)
        degree = int(round(np.sqrt(model['colors'].shape[1])))-1
    render_lock = threading.Lock()
    calibration = json.loads((bundle/'reports/InputManifest.json').read_text())['camera']
    camera_fov = 2*np.arctan(calibration['height']/(2*calibration['K'][1][1]))
    poses = np.atleast_2d(np.loadtxt(bundle/'poses/keyframes.txt'))
    if manifest.get('registration'):
        name = 'poses/dense_keyframes.txt'
        if sha256(bundle/name) != manifest['artifacts'][name]['sha256']:
            raise ValueError('Dense camera trajectory checksum mismatch')
        poses = np.atleast_2d(np.loadtxt(bundle/name))
        poses[:, 1:4] = registration.inverse_positions(poses[:, 1:4])
        rotations = registration.inverse_rotations(Rotation.from_quat(poses[:, 4:8]).as_matrix())
        poses[:, 4:8] = Rotation.from_matrix(rotations).as_quat()
    positions = poses[:, 1:4]
    demo = None
    demo_directory = bundle/'trajectories/demo'
    if (demo_directory/'RouteManifest.json').is_file():
        proof = json.loads((demo_directory/'RouteManifest.json').read_text())
        if (proof['atlas_sha256'] != manifest['bundle_id']
                or proof['dense_ply_sha256'] != manifest['artifacts'][map_asset]['sha256']
                or sha256(demo_directory/'route.json') != proof['artifacts']['route.json']):
            raise ValueError('Demonstration route belongs to a different map or changed')
        demo = json.loads((demo_directory/'route.json').read_text())
    initial_index = demo['waypoints'][0]['source_keyframe_index'] if demo else 0
    server = viser.ViserServer(host='127.0.0.1', port=a.port, label='DECXIN reference mission')
    server.scene.world_axes.visible = False
    cloud_handle, cloud_points, cloud_status = None, None, None
    if colored:
        from plyfile import PlyData
        def load_cloud(name, size=.025):
            nonlocal cloud_handle, cloud_points
            asset = 'dense/'+name
            if sha256(bundle/asset) != manifest['artifacts'][asset]['sha256']:
                raise ValueError('Colored cloud checksum mismatch')
            vertices = PlyData.read(bundle/asset)['vertex'].data
            cloud_points = np.stack([vertices[n] for n in ('x', 'y', 'z')], -1).astype(np.float32)
            cloud_points = registration.inverse_positions(cloud_points).astype(np.float32)
            colors = np.stack([vertices[n] for n in ('red', 'green', 'blue')], -1).astype(np.uint8)
            if cloud_handle is not None:
                cloud_handle.remove()
            cloud_handle = server.scene.add_point_cloud('/dense_cloud', points=cloud_points,
                colors=colors, point_size=size, point_shape='circle', point_shading='flat', precision='float32')
            if cloud_status is not None:
                cloud_status.content = f'Displayed: {len(cloud_points):,} colored points.'
        load_cloud('web_4cm.ply')
    count_text = f"{manifest['dense_points']:,} colored surface points" if colored else f"{manifest['gaussians']:,} Gaussians"
    scene_name='Lobby' if '012931' in bundle.name else ('Lab' if '013320' in bundle.name else 'Selected')
    server.gui.add_markdown(f'**{scene_name} dense map and camera localization**\n\n'
        f"Native frame: `{manifest['native_frame']}`. {count_text}.\n\n"
        'Coordinates are metres. Select a local origin and North heading; this is not surveyed geographic ground truth. '
        'Targets describe the camera center. Mission controls publish shared state; they do not command an autopilot.')
    connection = server.gui.add_markdown('Connecting to the onboard mission service…')
    feedback = server.gui.add_markdown('Shift-click a visible surface to position the cursor, then adjust its XYZ or drag the arrows.')
    status_text = server.gui.add_markdown('Waiting for localization.')
    with server.gui.add_folder('Scene switch and recorded demo'):
        scene_choice=server.gui.add_dropdown('Dataset',options=('Lobby','Lab'),initial_value='Lobby' if '012931' in bundle.name else 'Lab')
        run_scene=server.gui.add_button('Run selected dataset once')
        stop_demo=server.gui.add_button('Stop recorded demo')
        view_last_demo=server.gui.add_button('View last replay camera')
        server.gui.add_markdown('[Open Lobby viewer](http://127.0.0.1:8088) · [Open Lab viewer](http://127.0.0.1:8090)')
        demo_text=server.gui.add_markdown('Recorded demo stopped. Scene selection switches the map, reference and route together.')
    with server.gui.add_folder('Inspect map'):
        if colored:
            cloud_status = server.gui.add_markdown(f'Displayed: {len(cloud_points):,} colored points.')
            detail = server.gui.add_dropdown('Point detail', options=('Fast 8 cm', 'Balanced 4 cm', 'Full 2 cm'), initial_value='Balanced 4 cm')
            point_size = server.gui.add_slider('Point size (m)', min=.005, max=.08, step=.005, initial_value=.025)
            @detail.on_update
            def change_detail(_):
                names = {'Fast 8 cm': 'overview_8cm.ply', 'Balanced 4 cm': 'web_4cm.ply', 'Full 2 cm': 'point_cloud.ply'}
                load_cloud(names[detail.value], point_size.value)
            @point_size.on_update
            def change_size(_):
                cloud_handle.point_size = point_size.value
        recorded = server.gui.add_slider('Recorded camera', min=0, max=len(poses)-1, step=1, initial_value=initial_index)
        go_recorded = server.gui.add_button('View from recorded camera')
        follow_live = server.gui.add_checkbox('Follow localized camera', initial_value=False)
        show_path = server.gui.add_checkbox('Show recorded camera path', initial_value=False)
        show_cursor = server.gui.add_checkbox('Show waypoint cursor', initial_value=False)
        cursor_xyz = server.gui.add_vector3('Cursor native XYZ (m)', initial_value=tuple(positions[0]), step=.05)
    with server.gui.add_folder('Define local frame'):
        origin = server.gui.add_vector3('Origin native XYZ (m)', initial_value=tuple(positions[0]), step=.05)
        north = server.gui.add_vector3('North point native XYZ (m)', initial_value=tuple(positions[0]+[0, 1, 0]), step=.05)
        up = server.gui.add_vector3('Up direction in native frame', initial_value=(0., 0., 1.), step=.01)
        origin_button = server.gui.add_button('Use cursor as origin')
        north_button = server.gui.add_button('Use cursor as North point')
        frame_button = server.gui.add_button('Save local frame')
    with server.gui.add_folder('Shared waypoints'):
        show_all_waypoints = server.gui.add_checkbox('Show all waypoint labels', initial_value=False)
        heading = server.gui.add_number('Heading clockwise from North (deg)', initial_value=0., step=5.)
        radius = server.gui.add_number('Acceptance radius (m)', initial_value=.5, min=.1, max=5., step=.1)
        add_button = server.gui.add_button('Append cursor as waypoint')
        activate = server.gui.add_button('Activate next target')
        pause = server.gui.add_button('Pause mission')
        advance = server.gui.add_button('Confirm target reached')
        clear = server.gui.add_button('Clear all waypoints')
        target_text = server.gui.add_markdown('No target selected.')
        task_text = server.gui.add_markdown('Task point: final trajectory waypoint.')
    cursor = server.scene.add_transform_controls('/cursor', position=positions[0],
        scale=.15, disable_rotations=True, depth_test=False, visible=False)
    path = server.scene.add_line_segments('/recorded_path',
        points=np.stack([positions[:-1], positions[1:]], axis=1).astype(np.float32),
        colors=(40, 200, 90), line_width=2., visible=False)
    live_camera = server.scene.add_frame('/live_camera', axes_length=.25, axes_radius=.008, visible=False)
    live_label = server.scene.add_label('/live_label', 'Localized camera', visible=False)
    trajectory_marker=server.scene.add_frame('/trajectory_position',axes_length=.3,axes_radius=.012,visible=False)
    trajectory_label=server.scene.add_label('/trajectory_position_label','Trajectory position',visible=False)
    task_marker=server.scene.add_frame('/task_point',axes_length=.4,axes_radius=.015,visible=False)
    task_label=server.scene.add_label('/task_point_label','TASK: final trajectory point',visible=False)
    replay_camera=server.scene.add_frame('/last_replay_camera',axes_length=.25,axes_radius=.008,visible=False)
    replay_label=server.scene.add_label('/last_replay_camera_label','Last replay camera (recording ended)',visible=False)
    measured_path=None;measured_points=None;measured_count=-1
    enu_labels=[]
    waypoint_handles, frame_handle = [], None
    dirty = set()
    if demo:
        with server.gui.add_folder('Recorded demonstration route'):
            trim = demo['trim']
            server.gui.add_markdown(f"{demo['waypoint_count']} camera waypoints; "
                f"retained recording interval {trim['retained_start_s']:.1f}–{trim['retained_end_s']:.1f} s. "
                'Beginning and ground-handling ending excluded.')
            show_demo = server.gui.add_checkbox('Show demonstration route', initial_value=True)
            demo_start = server.gui.add_button('View route start')
        demo_positions = np.array([w['position_native_m'] for w in demo['waypoints']], dtype=np.float32)
        demo_handles = [server.scene.add_line_segments('/demo_route/path',
            points=np.stack([demo_positions[:-1],demo_positions[1:]],axis=1),colors=(255,165,30),line_width=3.),
            server.scene.add_point_cloud('/demo_route/points',points=demo_positions,
                colors=np.tile(np.array([255,165,30],dtype=np.uint8),(len(demo_positions),1)),point_size=.06),
            server.scene.add_label('/demo_route/start','Demo start',position=demo_positions[0]),
            server.scene.add_label('/demo_route/end','Demo end',position=demo_positions[-1])]
        @show_demo.on_update
        def toggle_demo(_):
            for handle in demo_handles:
                handle.visible = show_demo.value
        @demo_start.on_click
        def inspect_demo_start(event):
            waypoint = demo['waypoints'][0]
            move_camera(event.client,waypoint['position_native_m'],waypoint['quaternion_native_xyzw'])

    def message(text):
        feedback.content = text

    def command(operation, **values):
        try:
            state = api.command(operation, **values)
            message(f"Saved mission revision {state['revision']} on the OPi.")
        except Exception as e:
            message('Edit was not accepted: '+str(e))

    @run_scene.on_click
    def run_selected_scene(_):
        command('switch_demo_scene',scene=scene_choice.value.lower())
    @stop_demo.on_click
    def stop_recorded_demo(_):
        command('switch_demo_scene',scene='stop')
    @view_last_demo.on_click
    def inspect_last_replay(event):
        state,_,_=api.snapshot();replay=(state or {}).get('demo',{})
        if replay.get('camera_position_native_m') is not None:
            move_camera(event.client,replay['camera_position_native_m'],replay['camera_quaternion_native_xyzw'])

    @cursor.on_update
    def cursor_changed(_):
        cursor_xyz.value = tuple(cursor.position)

    @cursor_xyz.on_update
    def numeric_cursor(_):
        cursor.position = cursor_xyz.value

    @show_cursor.on_update
    def toggle_cursor(_):
        cursor.visible = show_cursor.value

    @origin_button.on_click
    def choose_origin(_):
        origin.value = tuple(cursor.position)

    @north_button.on_click
    def choose_north(_):
        north.value = tuple(cursor.position)

    @frame_button.on_click
    def save_frame(_):
        command('set_frame', origin_native_m=list(origin.value),
            north_point_native_m=list(north.value), up_native=list(up.value))

    @add_button.on_click
    def add_waypoint(_):
        command('add_waypoint', position_native_m=list(cursor.position),
            heading_deg_north=heading.value, acceptance_radius_m=radius.value)

    for button, operation in [(activate, 'activate'), (pause, 'pause'),
                              (advance, 'mark_reached'), (clear, 'clear')]:
        button.on_click(lambda _, operation=operation: command(operation))

    @show_path.on_update
    def toggle_path(_):
        path.visible = show_path.value

    def move_camera(client, position, quaternion):
        rotation = Rotation.from_quat(quaternion).as_matrix()
        with client.atomic():
            client.camera.position = position
            client.camera.wxyz = np.asarray(quaternion)[[3, 0, 1, 2]]
            client.camera.up_direction = -rotation[:, 1]
            client.camera.fov = camera_fov
        dirty.add(client.client_id)

    @go_recorded.on_click
    def inspect_camera(event):
        row = poses[int(recorded.value)]
        move_camera(event.client, row[1:4], row[4:8])

    @server.on_client_connect
    def connected(client):
        row = poses[int(recorded.value)]
        move_camera(client, row[1:4], row[4:8])
        @client.camera.on_update
        def camera_changed(_):
            dirty.add(client.client_id)

    def render(Twc, K, width, height):
        # The browser, cursor and mission remain in the saved sparse reference.
        # Transform only the rendering camera into the independent dense frame;
        # this preserves the full view-dependent SH appearance without rotating
        # or rewriting the Gaussian model itself.
        dense_camera = camera_in_dense_frame(Twc, registration)
        with render_lock, torch.inference_mode():
            colors, alphas, _ = rasterization(**model,
                viewmats=torch.tensor(np.linalg.inv(dense_camera), dtype=torch.float32, device='cuda')[None],
                Ks=torch.tensor(K, dtype=torch.float32, device='cuda')[None], width=width, height=height,
                packed=True, sh_degree=degree, render_mode='RGB+ED', rasterize_mode='classic',
                near_plane=.03*registration.scale, far_plane=100.*registration.scale)
            result = colors[0].cpu().numpy()
            result[..., 3] /= registration.scale  # Return depth in reference metres.
            return result, alphas[0, ..., 0].cpu().numpy()

    @server.scene.on_pointer_event('click', modifier='shift')
    def select_surface(event):
        try:
            fwd = np.asarray(event.ray_direction); fwd /= np.linalg.norm(fwd)
            if colored:
                relative = cloud_points-np.asarray(event.ray_origin)
                along = relative @ fwd
                squared = np.maximum(0, np.einsum('ij,ij->i', relative, relative)-along**2)
                keep = np.flatnonzero((along > .03) & (squared < np.maximum(.015, .004*along)**2))
                if not len(keep):
                    raise ValueError('No reconstructed surface under the cursor; use XYZ or drag the arrows')
                cursor.position = cloud_points[keep[np.argmin(along[keep])]]
                cursor_xyz.value = tuple(cursor.position)
                show_cursor.value = True
                return message('Cursor placed on the colored surface cloud. Adjust its height for the camera waypoint.')
            sky = np.array([0., 0., 1.]) if abs(fwd[2]) < .95 else np.array([0., 1., 0.])
            right = np.cross(fwd, sky); right /= np.linalg.norm(right)
            T = np.eye(4); T[:3, :3] = np.stack([right, np.cross(fwd, right), fwd], axis=1)
            T[:3, 3] = event.ray_origin
            image, alpha = render(T, [[500., 0, 2.5], [0, 500., 2.5], [0, 0, 1]], 5, 5)
            z = float(image[2, 2, 3])
            if alpha[2, 2] < .7 or not .03 < z < 100:
                raise ValueError('No opaque surface on this ray; use the cursor arrows or XYZ fields')
            cursor.position = np.asarray(event.ray_origin)+fwd*z
            cursor_xyz.value = tuple(cursor.position)
            show_cursor.value = True
            message('Cursor placed at rendered surface depth. Adjust its height before adding a camera waypoint.')
        except Exception as e:
            message(str(e))

    revision, last_pose_stamp = None, None
    @show_all_waypoints.on_update
    def change_waypoint_labels(_):
        nonlocal revision
        revision = None
    save_json(bundle/'reports/MissionViewer.json', dict(renderer='browser WebGL colored points' if colored else 'gsplat CUDA full SH',
        native_frame=manifest['native_frame'], atlas_sha256=manifest['bundle_id'], world_scale=1.,
        dense_from_reference=registration.as_dict(),
        bind='127.0.0.1', port=a.port, authoritative_mission='OPi', vehicle_commands_enabled=False))
    while True:
        started = time.monotonic()
        state, fresh, error = api.snapshot()
        connection.content = ('OPi mission connected.' if fresh else 'OPi mission disconnected: '+error)
        if state is not None:
            valid = fresh and state['localization_valid']
            pose = state['pose']
            live_camera.visible = live_label.visible = bool(valid and pose)
            if valid and pose:
                live_camera.position = pose['position_native_m']
                live_camera.wxyz = np.asarray(pose['quaternion_native_xyzw'])[[3, 0, 1, 2]]
                live_label.position = np.asarray(pose['position_native_m'])+[0, 0, .3]
                status_text.content = 'Localized camera: native XYZ '+str(np.round(pose['position_native_m'], 3).tolist())
                if 'position_enu_m' in pose:
                    status_text.content = 'Camera ENU (East, North, Up): '+str(np.round(pose['position_enu_m'],3).tolist())+'\n\nNative XYZ: '+str(np.round(pose['position_native_m'],3).tolist())
                if 'position_neu_m' in pose:
                    status_text.content += '\n\nLocal North, East, Up '+str(np.round(pose['position_neu_m'], 3).tolist())
                if follow_live.value and pose['stamp_ns'] != last_pose_stamp:
                    for client in server.get_clients().values():
                        move_camera(client, pose['position_native_m'], pose['quaternion_native_xyzw'])
                last_pose_stamp = pose['stamp_ns']
            else:
                status_text.content = 'Localization unavailable. Target is not valid.'
            recorded_demo=state.get('demo')
            playback=recorded_demo if recorded_demo and not state['active'] and (recorded_demo['running'] or not state['localization_valid']) else None
            displayed_index=playback['trajectory_index'] if playback else state['next_index']
            key = (state['revision'], state['frame_revision'],displayed_index)
            if key != revision:
                revision = key
                for handle in waypoint_handles:
                    handle.remove()
                waypoint_handles = []
                for i, waypoint in enumerate(state['waypoints']):
                    pnt = waypoint['position_native_m']
                    label = f"{i+1}"+(' TRAJECTORY' if playback and i==displayed_index else (' NEXT' if i==displayed_index else ''))+(' TASK' if i==len(state['waypoints'])-1 else '')
                    visible = show_all_waypoints.value or i == displayed_index or i==len(state['waypoints'])-1
                    waypoint_handles.append(server.scene.add_label(f'/waypoints/{i}/label', label, position=pnt, visible=visible))
                    waypoint_handles.append(server.scene.add_frame(f'/waypoints/{i}/frame', position=pnt,
                        axes_length=.12, axes_radius=.006, visible=visible))
                if frame_handle:
                    frame_handle.remove(); frame_handle = None
                for handle in enu_labels:handle.remove()
                enu_labels=[]
                if state['local_frame']:
                    local = state['local_frame']
                    T = np.array(local['T_local_native_map'])
                    frame_handle = server.scene.add_frame('/local_enu', position=local['origin_native_m'],
                        wxyz=Rotation.from_matrix(T[:3, :3].T).as_quat()[[3, 0, 1, 2]],
                        axes_length=1., axes_radius=.012)
                    origin.value, north.value, up.value = tuple(local['origin_native_m']), tuple(local['north_point_native_m']), tuple(local['up_native'])
                    for axis,name in enumerate(('East +X','North +Y','Up +Z')):
                        enu_labels.append(server.scene.add_label('/enu_label_'+str(axis),name,
                            position=np.array(local['origin_native_m'])+1.15*T[:3,:3].T[:,axis]))
            target = state['next_waypoint']
            if playback:
                trajectory_marker.visible=trajectory_label.visible=True
                trajectory_marker.position=playback['trajectory_position_native_m']
                trajectory_label.position=np.array(playback['trajectory_position_native_m'])+[0,0,.2]
                trajectory_label.text=f"Trajectory {playback['trajectory_index']+1}/{playback['waypoint_count']}"
                demo_text.content=('Recorded demo RUNNING' if playback['running'] else 'Recorded demo stopped')+f"; trajectory point {playback['trajectory_index']+1}/{playback['waypoint_count']}. RobotState uses ENU."
                target=state['waypoints'][playback['trajectory_index']] if state['waypoints'] else None
                historical=not playback['running'] and playback.get('camera_position_native_m') is not None
                replay_camera.visible=replay_label.visible=historical
                if historical:
                    replay_camera.position=playback['camera_position_native_m']
                    replay_camera.wxyz=np.array(playback['camera_quaternion_native_xyzw'])[[3,0,1,2]]
                    replay_label.position=np.array(playback['camera_position_native_m'])+[0,0,.2]
                trace=playback.get('camera_path_native_m',[])
                if measured_path:measured_path.visible=True
                if measured_points:measured_points.visible=True
                if len(trace)!=measured_count:
                    measured_count=len(trace)
                    if measured_path:measured_path.remove();measured_path=None
                    if measured_points:measured_points.remove();measured_points=None
                    if len(trace)>=2:
                        xyz=np.array(trace,dtype=np.float32);stamps=np.array(playback['camera_path_stamp_ns'],dtype=np.int64)
                        segments=np.stack([xyz[:-1],xyz[1:]],axis=1)[np.diff(stamps)<=1_000_000_000]
                        if len(segments):measured_path=server.scene.add_line_segments('/measured_camera_path',points=segments,colors=(20,180,255),line_width=2.)
                        measured_points=server.scene.add_point_cloud('/measured_camera_points',points=xyz,colors=np.tile(np.array([20,180,255],dtype=np.uint8),(len(xyz),1)),point_size=.025)
            else:
                trajectory_marker.visible=trajectory_label.visible=False
                replay_camera.visible=replay_label.visible=False
                if measured_path:measured_path.visible=False
                if measured_points:measured_points.visible=False
            if state['waypoints']:
                final=state['waypoints'][-1];task_marker.visible=task_label.visible=True
                task_marker.position=final['position_native_m'];task_label.position=np.array(final['position_native_m'])+[0,0,.4]
                task_text.content='Fixed task point: final waypoint.\n\nENU: '+str(np.round(final.get('position_enu_m',final['position_native_m']),3).tolist())
            else:
                task_marker.visible=task_label.visible=False
            if target:
                target_text.content = (f"Trajectory position: waypoint {target['id']+1}/{len(state['waypoints'])}. "+('DEMO RUNNING' if playback['running'] else 'DEMO STOPPED')) if playback else f"Next: waypoint {target['id']+1}. "+('ACTIVE' if fresh and state['target_valid'] else 'PAUSED / invalid')
                if 'position_enu_m' in target:
                    target_text.content += '\n\nENU (East, North, Up): '+str(np.round(target['position_enu_m'],3).tolist())
                if 'position_neu_m' in target:
                    target_text.content += '\n\nNorth, East, Up: '+str(np.round(target['position_neu_m'], 3).tolist())
            else:
                target_text.content = 'No remaining waypoint.'
        for client_id in list(dirty):
            dirty.discard(client_id)
            if colored:
                continue  # The browser renders points directly at its own frame rate.
            client = server.get_clients().get(client_id)
            if client is None:
                continue
            try:
                camera = client.camera
                aspect = float(camera.aspect)
                width = a.max_resolution if aspect >= 1 else max(128, int(a.max_resolution*aspect))
                height = max(128, int(width/aspect))
                focal = height/(2*np.tan(camera.fov/2))
                T = np.eye(4); T[:3, :3] = Rotation.from_quat(np.asarray(camera.wxyz)[[1, 2, 3, 0]]).as_matrix()
                T[:3, 3] = camera.position
                image, alpha = render(T, [[focal, 0, width/2], [0, focal, height/2], [0, 0, 1]], width, height)
                depth = image[..., 3].copy(); depth[alpha < .2] = 1e8
                client.scene.set_background_image(np.uint8(np.clip(image[..., :3], 0, 1)*255),
                    format='jpeg', jpeg_quality=88, depth=depth)
                if np.allclose(T[:3, 3], poses[int(recorded.value), 1:4], atol=1e-6):
                    expected = Rotation.from_quat(poses[int(recorded.value), 4:8]).as_matrix()
                    save_json(bundle/'reports/MissionCameraReadback.json', dict(recorded_index=int(recorded.value),
                        max_pose_matrix_difference=float(np.max(np.abs(T[:3, :3]-expected))), world_scale=1.))
            except (AssertionError, ValueError):
                dirty.add(client_id)
        time.sleep(max(.005, 1/a.fps-(time.monotonic()-started)))


if __name__ == '__main__':
    main()
