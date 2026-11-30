#!/usr/bin/env python3
"""Observe actual DDS RobotState and verify the unchanged UART encoder in memory."""
import argparse,json,sys,time
from pathlib import Path
import numpy as np
import rclpy
from robot_interfaces.msg import RobotState
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src/uav_super_bridge/scripts'))
from robot_state_serial_protocol import encode_robot_state,decode_frame
p=argparse.ArgumentParser();p.add_argument('scene',choices=('lobby','lab'));p.add_argument('--wait',type=float,default=120);a=p.parse_args()
code='012931' if a.scene=='lobby' else '013320'
b=ROOT/'maps'/f'decxin_{code}_st_calibrated_v1';route=json.loads((b/'trajectories/demo/route.json').read_text());mission=json.loads((b/'mission/mission.json').read_text());T=np.array(mission['local_frame']['T_local_native_map'])
points=np.array([w['position_native_m'] for w in route['waypoints']])@T[:3,:3].T+T[:3,3]
rclpy.init();node=rclpy.create_node('dense_demo_output_check');received=[]
def sample(msg):
 if msg.self_check_status==1 and msg.header.frame_id==f'decxin/scene_{code}/reference/local_enu':received.append(msg)
subscription=node.create_subscription(RobotState,'/uav/robot_state',sample,10)
deadline=time.monotonic()+a.wait
try:
 while not received:
  if time.monotonic()>deadline:raise TimeoutError('No valid scene-matched RobotState arrived')
  rclpy.spin_once(node,timeout_sec=.1)
 msg=received[-1]
 assert np.allclose(msg.task_position,points[-1],atol=1e-6,rtol=0)
 assert np.min(np.linalg.norm(points-np.array(msg.trajectory_position),axis=1))<1e-6
 assert list(msg.trajectory_velocity)==[0.,0.,0.]
 decoded=decode_frame(encode_robot_state(msg,1));assert decoded['task_position']==list(msg.task_position) and decoded['trajectory_position']==list(msg.trajectory_position)
 result=dict(passed=True,scene=a.scene,topic='/uav/robot_state',frame_id=msg.header.frame_id,sensor_position=[float(x) for x in msg.sensor_position],trajectory_position=[float(x) for x in msg.trajectory_position],task_position=[float(x) for x in msg.task_position],self_check_status=int(msg.self_check_status),task_is_last_waypoint=True,trajectory_is_recorded_waypoint=True,uart_codec_roundtrip=True,uart_device_opened=False)
 out=ROOT/'output/dense_demo'/f'RobotStateSample_{a.scene}.json';out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
finally:node.destroy_node();rclpy.try_shutdown()
