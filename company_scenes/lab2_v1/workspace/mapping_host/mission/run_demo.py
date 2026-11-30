#!/usr/bin/env python3
"""Switch and replay registered dense-map scenes with measured ENU RobotState."""
import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from datetime import datetime,timezone
from urllib.request import Request,urlopen

import cv2
import numpy as np
from . import demo_control as control
from .demo_state import DemoState
from .routing import output_routes
from .scenes import relative_file


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def worker():
    control.DIRECTORY.mkdir(parents=True,exist_ok=True)
    lock=(control.DIRECTORY/'.worker.lock').open('a')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:return
    import rclpy
    from rclpy.node import Node
    from std_msgs.msg import String,Header
    from geometry_msgs.msg import PoseStamped
    from robot_interfaces.msg import RobotState
    from rclpy.qos import QoSProfile,DurabilityPolicy
    rclpy.init();node=Node('dense_map_recorded_demo')
    state={'stage':'starting','pid':os.getpid(),'failure':None,'runs':[], 'vehicle_commands_enabled':False}
    def save(stage=None):
        if stage:state['stage']=stage
        state['updated_utc']=datetime.now(timezone.utc).isoformat();control.atomic_json(control.DIRECTORY/'status.json',state)
    child=None;model=None;scene_pub=None;output=None
    try:
        # Refuse any other live SLAM or RobotState owner rather than mixing scenes.
        for p in Path('/proc').iterdir():
            if not p.name.isdecimal():continue
            try:
                a=(p/'cmdline').read_bytes().split(bytes([0]))
                if a and Path(os.fsdecode(a[0])).name=='orb_slam3_si_node':raise RuntimeError('An existing SLAM session must stop before the recorded demo')
            except (PermissionError,FileNotFoundError,ProcessLookupError):pass
        for _ in range(10):rclpy.spin_once(node,timeout_sec=.05)
        if node.count_publishers('/uav/robot_state'):raise RuntimeError('Another /uav/robot_state publisher is active')
        if any(node.count_publishers(topic) for topic in ('/decxin/left/image_raw','/decxin/right/image_raw','/decxin/imu')):
            raise RuntimeError('Another camera/IMU publisher is active; recorded demo inputs must remain separate')
        robot_pub=node.create_publisher(RobotState,'/uav/robot_state',10)
        demo_pub=node.create_publisher(String,'/decxin/demo/status',10)
        def status_input(m):
            if model:
                try:model.ingest_status(json.loads(m.data),time.monotonic())
                except (ValueError,TypeError):pass
        def pose_input(m):
            if model:
                p,q=m.pose.position,m.pose.orientation
                model.ingest_pose(m.header.frame_id,m.header.stamp.sec*10**9+m.header.stamp.nanosec,[p.x,p.y,p.z],[q.x,q.y,q.z,q.w],time.monotonic())
        def ack_input(m):
            if model:model.acknowledge(m.stamp.sec*10**9+m.stamp.nanosec)
        subscriptions=[node.create_subscription(String,'/orb_slam3_si/status',status_input,20),
            node.create_subscription(PoseStamped,'/orb_slam3_si/reference_pose',pose_input,20),
            node.create_subscription(Header,'/orb_slam3_si/processed_frame',ack_input,20)]
        last_request=None;queue=[]
        while rclpy.ok():
            request=json.loads((control.DIRECTORY/'request.json').read_text())
            if request['id']!=last_request:
                last_request=request['id']
                queue=[name for name, entry in control.SCENES.items() if not entry.get('live_only', False)] if request['scene'] in ('both','all') else ([] if request['scene']=='stop' else [request['scene']])
                state['request']=request
            if not queue:break
            scene=queue.pop(0);entry=control.SCENES[scene]
            if entry.get('live_only', False):raise ValueError('Live-only scenes cannot run recorded replay')
            bundle=control.bundle(scene)
            route=json.loads((bundle/'trajectories/demo/route.json').read_text());manifest=json.loads((bundle/'reference_bundle.json').read_text())
            if sha(bundle/'atlas/Map.osa')!=manifest['bundle_id'] or route['atlas_sha256']!=manifest['bundle_id']:raise ValueError('Demo reference atlas mismatch')
            token=(bundle/'mission/api_token').read_text().strip()
            def mission():
                with urlopen(Request(f"http://127.0.0.1:{entry['mission_port']}/state",headers={'Authorization':'Bearer '+token}),timeout=2) as response:return json.load(response)
            current=mission();identity=f"{manifest['bundle_id']}:{manifest['map_id']}:{manifest['init_kf_id']}"
            if (current['map_id']!=identity or not current['local_frame'] or current['active']
                    or len(current['waypoints'])!=len(route['waypoints'])
                    or not np.allclose([w['position_native_m'] for w in current['waypoints']],[w['position_native_m'] for w in route['waypoints']],atol=1e-8,rtol=0)):
                raise ValueError('Demo requires its matching installed route and defined ENU frame, with mission paused')
            namespace=entry['output_namespace']
            T=current['local_frame']['T_local_native_map'];frame=output_routes(namespace)['output_frames']['enu']
            camera=cv2.FileStorage(str(bundle/'calibration/source.yaml'),cv2.FILE_STORAGE_READ);shift=round(camera.getNode('Camera.timeshift').real()*1e9);camera.release()
            model=DemoState(route,T,identity,frame,shift,current['frame_revision'])
            scene_pub=node.create_publisher(RobotState,namespace+'/robot_state',10)
            task_pub=node.create_publisher(PoseStamped,namespace+'/task_point',QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL))
            trajectory_pub=node.create_publisher(PoseStamped,namespace+'/trajectory_position',10)
            target=PoseStamped();target.header.frame_id=frame;target.header.stamp=node.get_clock().now().to_msg()
            target.pose.position.x,target.pose.position.y,target.pose.position.z=model.task.tolist()
            target.pose.orientation.z,target.pose.orientation.w=np.sin(model.task_yaw/2),np.cos(model.task_yaw/2);task_pub.publish(target)
            run=control.DIRECTORY/'runs'/(datetime.now().strftime('%Y%m%d_%H%M%S_')+scene+'_'+last_request[:8]);run.mkdir(parents=True)
            output=run/'replay';log=(run/'replay.log').open('w');csv_file=(run/'robot_state.csv').open('w',newline='')
            writer=csv.writer(csv_file);writer.writerow(['wall_time','pose_stamp_ns','trajectory_index','self_check_status','sensor_x_enu','sensor_y_enu','sensor_z_enu','trajectory_x_enu','trajectory_y_enu','trajectory_z_enu','task_x_enu','task_y_enu','task_z_enu'])
            command=[sys.executable,str(control.ROOT/'orb_slam3_si/scripts/replay.py'),
                str(relative_file(control.ROOT,entry['recording'])),
                '--output',str(output),'--settings',str(bundle/'calibration/source.yaml'),
                '--reference-map',str(bundle/'atlas/Map.osa'),'--tracking-mode','stereo_inertial',
                '--seconds',str(route['trim']['requested_end_s']+.6),'--max-fps',str(entry['max_fps']),
                '--imu-conversion',entry['imu_conversion'],'--playback-rate','1']
            child=subprocess.Popen(command,cwd=control.ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            state.update(scene=scene,viewer=f"http://127.0.0.1:8080/?scene={scene}",run=str(run),replay_pid=child.pid,
                task_position_enu_m=model.task.tolist(),frame_id=frame,trajectory_points=len(model.points));save('replaying')
            last_tick=last_save=0.;valid_snapshots=0;cancelled=False
            while child.poll() is None:
                rclpy.spin_once(node,timeout_sec=.01);now=time.monotonic()
                request_now=json.loads((control.DIRECTORY/'request.json').read_text())
                if request_now['id']!=last_request:
                    cancelled=True;os.killpg(child.pid,signal.SIGINT);save('switching_scene')
                    deadline=now+180
                    while child.poll() is None:
                        rclpy.spin_once(node,timeout_sec=.05)
                        if time.monotonic()>deadline:raise TimeoutError('Owned replay did not stop during scene switch')
                    break
                if now-last_tick>=.02:
                    snap=model.snapshot(now);msg=RobotState();msg.header.frame_id=frame;msg.header.stamp=node.get_clock().now().to_msg()
                    msg.sensor_position=snap['sensor_position_enu_m'];msg.sensor_velocity=snap['sensor_velocity_enu_mps']
                    msg.trajectory_position=snap['robot_trajectory_position_enu_m'];msg.trajectory_velocity=[0.,0.,0.]
                    msg.task_position=snap['task_position_enu_m'];msg.task_yaw=snap['task_yaw_enu_rad'];msg.self_check_status=snap['self_check_status']
                    robot_pub.publish(msg);scene_pub.publish(msg);valid_snapshots+=msg.self_check_status
                    if msg.self_check_status:
                        pose=PoseStamped();pose.header=msg.header;pose.pose.position.x,pose.pose.position.y,pose.pose.position.z=snap['trajectory_position_enu_m'];pose.pose.orientation.w=1.;trajectory_pub.publish(pose)
                    writer.writerow([time.time(),model.pose_stamp,model.index,msg.self_check_status,*msg.sensor_position,*msg.trajectory_position,*msg.task_position]);last_tick=now
                if now-last_save>=.2:
                    snap=model.snapshot(now);snap.update(scene=scene,viewer=state['viewer'],run=str(run),route_sha256=sha(bundle/'trajectories/demo/route.json'))
                    control.atomic_json(bundle/'mission/demo.json',snap)
                    text=String();text.data=json.dumps(snap);demo_pub.publish(text)
                    state.update(trajectory_index=model.index,accepted_reference_poses=model.accepted,self_check_status=snap['self_check_status']);save();last_save=now
            csv_file.close();log.close();returncode=child.returncode;child=None
            final=model.snapshot(time.monotonic(),running=False);final.update(scene=scene,run=str(run),cancelled=cancelled)
            control.atomic_json(bundle/'mission/demo.json',final)
            # Publish explicit invalidation on the standard ROS interface.
            msg=RobotState();msg.header.frame_id=frame;msg.header.stamp=node.get_clock().now().to_msg();msg.sensor_position=model.sensor.tolist();msg.trajectory_position=model.sensor.tolist();msg.task_position=model.task.tolist();msg.task_yaw=model.task_yaw;msg.self_check_status=0
            for _ in range(3):robot_pub.publish(msg);scene_pub.publish(msg);rclpy.spin_once(node,timeout_sec=.02)
            with (run/'robot_state.csv').open() as file:
                scheduled_indices={int(row['trajectory_index']) for row in csv.DictReader(file)}
            report=dict(scene=scene,passed=bool(not cancelled and returncode==0 and model.accepted>=3 and valid_snapshots>0 and model.index==len(model.points)-1 and len(scheduled_indices)==len(model.points)),
                cancelled=cancelled,returncode=returncode,accepted_reference_poses=model.accepted,robot_state_valid_samples=valid_snapshots,
                route_points=len(model.points),scheduled_points=len(scheduled_indices),last_trajectory_index=model.index,
                task_position_enu_m=model.task.tolist(),task_is_last_route_point=True,frame_id=frame,
                atlas_unchanged=sha(bundle/'atlas/Map.osa')==manifest['bundle_id'],output=str(run),
                physical_camera_started=False,uart_started=False,vehicle_commands_enabled=False)
            control.atomic_json(run/'DemoReport.json',report);state['runs'].append(report)
            node.destroy_publisher(scene_pub);node.destroy_publisher(task_pub);node.destroy_publisher(trajectory_pub);scene_pub=None;model=None
            save('scene_complete' if report['passed'] else ('scene_switched' if cancelled else 'scene_failed'))
            if not report['passed'] and not cancelled:raise RuntimeError('Recorded demo validation failed: '+str(run/'DemoReport.json'))
            if cancelled:continue
        completed=[x for x in state['runs'] if not x['cancelled']]
        save('complete' if completed and all(x['passed'] for x in completed) and request['scene']!='stop' else 'stopped')
    except BaseException as error:
        state['failure']=f'{type(error).__name__}: {error}';save('failed');raise
    finally:
        if child and child.poll() is None:
            os.killpg(child.pid,signal.SIGINT);child.wait(timeout=180)
        if model and state.get('scene'):
            b=control.bundle(state['scene'])
            control.atomic_json(b/'mission/demo.json',dict(model.snapshot(time.monotonic(),running=False),scene=state['scene']))
        node.destroy_node();rclpy.try_shutdown();lock.close()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('scene',nargs='?',default='status',choices=(*control.SCENES,'both','all','stop','status'));p.add_argument('--worker',action='store_true');a=p.parse_args()
    if a.worker:return worker()
    result=control.status() if a.scene=='status' else control.submit(a.scene)
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
