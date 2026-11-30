#!/usr/bin/env python3
"""Create a verified client interface workbook without spreadsheet dependencies."""
import argparse
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import struct
import sys
from xml.etree import ElementTree as ET
import zipfile
import zlib
from zoneinfo import ZoneInfo
import yaml
from configure_uav_uart import UARTS

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output', type=Path, default=ROOT/'output_decxin/robot_state_interface_yaw_20261108',
                    help='Client handoff directory; use a new directory for a new contract review')
parser.add_argument('--document-date', help='Date recorded in the handoff, YYYY-MM-DD; default is current Los Angeles date')
args = parser.parse_args()
OUT = args.output.resolve()
OUT.mkdir(parents=True, exist_ok=True)
DOCUMENT_DATE=(datetime.strptime(args.document_date, '%Y-%m-%d').date().isoformat()
               if args.document_date else datetime.now(ZoneInfo('America/Los_Angeles')).date().isoformat())
serial_parameters=yaml.safe_load((ROOT/'src/uav_super_bridge/config/uart.yaml').read_text())['robot_state_serial']['ros__parameters']
SERIAL_DEVICE=serial_parameters['serial_device']
UART_NUMBER=int(Path(SERIAL_DEVICE).name.removeprefix('ttyS'))
UART_INFO=UARTS[UART_NUMBER]
UART_NAME=f'UART{UART_NUMBER}_{UART_INFO["mux"].upper()}'
AUDIT_DIRECTORY='uart_port_audit_20261021' if UART_NUMBER==6 else f'uart{UART_NUMBER}_port_audit'
sys.path.insert(0,str(ROOT/'src/uav_super_bridge/scripts'))
from robot_state_serial_protocol import encode_robot_state, decode_frame, MAGIC, VECTORS
from robot_interfaces.msg import RobotState
from rclpy.serialization import serialize_message, deserialize_message

msg=RobotState()
msg.header.frame_id='map';msg.header.stamp.sec=42;msg.header.stamp.nanosec=123456789
for index,name in enumerate(VECTORS):setattr(msg,name,[index+.125,-index-.25,index+10.5])
msg.task_yaw=1.25;msg.self_check_status=1;msg.sensor_yaw=-.75
cdr=serialize_message(msg);uart=encode_robot_state(msg,7)
assert len(cdr)==92 and cdr[:4]==bytes.fromhex('00 01 00 00')
assert len(uart)==91 and uart[:2]==bytes.fromhex('A5 5B')
assert deserialize_message(cdr,RobotState)==msg
assert struct.unpack_from('<iI',cdr,4)==(42,123456789)
assert struct.unpack_from('<I',cdr,12)[0]==4 and cdr[16:20]==b'map\x00'
assert struct.unpack_from('<I',uart,2)[0]==7
assert struct.unpack_from('<iI',uart,6)==(42,123456789)
assert uart[14]==3 and uart[15:18]==b'map'
decoded=decode_frame(uart)
assert decoded['sequence']==7

HEADERS=['COBID','Byte','Bit¹','Size (bytes)','ROS Type / Wire Type','VariableName','Description','AdditionalDescription']
def row(start,size,kind,name,description,extra,bit='0'):
    return ['—',str(start) if size==1 else f'{start}–{start+size-1}',bit,size,kind,name,description,extra]

cdr_rows=[
 row(0,4,'Serialization metadata','CDR encapsulation','Serialized-payload representation','00 01 = classic CDR little-endian; 00 00 = zero representation options; not a RobotState.msg field'),
 row(4,4,'int32','header.stamp.sec','Publication timestamp, seconds','ROS clock; not the latest pose acquisition timestamp'),
 row(8,4,'uint32','header.stamp.nanosec','Timestamp fractional part','0–999999999 nanoseconds'),
 row(12,4,'uint32 (serialization)','Serialized string length','Length of encoded frame ID','4 for map plus terminating NUL; little-endian 04 00 00 00'),
 row(16,4,'string data','header.frame_id','Coordinate frame','map plus NUL: 6D 61 70 00'),
 row(20,12,'float32[3]','sensor_position','Left-camera position','[x,y,z], meters in map; component starts 20,24,28'),
 row(32,12,'float32[3]','sensor_velocity','Left-camera linear velocity','[vx,vy,vz], m/s in map; component starts 32,36,40'),
 row(44,12,'float32[3]','task_position','Manually supplied task position','[x,y,z], meters in map; component starts 44,48,52'),
 row(56,4,'float32','task_yaw','Manually supplied task heading','Radians about positive map Z'),
 row(60,1,'uint8','self_check_status','Publisher readiness','0 = not ready/failure; 1 = ready; exact conditions depend on publisher mode'),
 row(61,3,'Serialization padding','—','Alignment before the next float32','No application data; do not interpret padding as a field','—'),
 row(64,12,'float32[3]','trajectory_position','Current planned target position','[x,y,z], meters in map; all zero in SLAM-only mode; component starts 64,68,72'),
 row(76,12,'float32[3]','trajectory_velocity','Current planned target velocity','[vx,vy,vz], m/s in map; all zero in SLAM-only mode; component starts 76,80,84'),
 row(88,4,'float32','sensor_yaw','Measured camera viewing heading','Radians; optical +Z projected into map XY; +X=0, +Y=+pi/2; not task_yaw or compass north'),
]
uart_rows=[
 row(0,2,'uint8[2] (transport)','sync','Packet synchronization marker','Hex A5 5B identifies the yaw layout; no separate version, flags, or payload-length field'),
 row(2,4,'uint32 (transport)','sequence','Transmit sequence number','Example 7; wraps modulo 2^32; resets on transmitter restart'),
 row(6,4,'int32','header.stamp.sec','Original ROS publication timestamp','Same value as source RobotState; no clock conversion'),
 row(10,4,'uint32','header.stamp.nanosec','Timestamp fractional part','0–999999999 nanoseconds'),
 row(14,1,'uint8 (transport)','frame_id_length','UTF-8 frame ID byte count','3 for map; excludes NUL; allowed 0–63; total packet length = 88 + this value'),
 row(15,3,'UTF-8 string data','header.frame_id','Coordinate frame','map: 6D 61 70; no terminating NUL'),
 row(18,12,'float32[3]','sensor_position','Left-camera position','[x,y,z], meters in map; component starts 18,22,26'),
 row(30,12,'float32[3]','sensor_velocity','Left-camera linear velocity','[vx,vy,vz], m/s in map; component starts 30,34,38'),
 row(42,12,'float32[3]','task_position','Manually supplied task position','[x,y,z], meters in map; component starts 42,46,50'),
 row(54,4,'float32','task_yaw','Manually supplied task heading','Radians about positive map Z'),
 row(58,1,'uint8','self_check_status','Original publisher readiness','0 = not ready/failure; 1 = ready; exact conditions depend on publisher mode'),
 row(59,12,'float32[3]','trajectory_position','Current planned target position','[x,y,z], meters in map; no alignment padding; component starts 59,63,67'),
 row(71,12,'float32[3]','trajectory_velocity','Current planned target velocity','[vx,vy,vz], m/s in map; no alignment padding; component starts 71,75,79'),
 row(83,4,'float32','sensor_yaw','Measured camera viewing heading','Radians; optical +Z projected into map XY; +X=0, +Y=+pi/2; not task_yaw or compass north'),
 row(87,4,'uint32 (transport)','crc32','CRC-32/ISO-HDLC checksum','Little-endian; zlib.crc32(packet[0:87]) & 0xFFFFFFFF; excludes CRC bytes'),
]
UART_HEADERS=['Port¹',*HEADERS[1:]]
for uart_row in uart_rows:
    uart_row[0]=SERIAL_DEVICE+'¹'

# Validate every field boundary against actual serializer output, not a hand-sized C struct.
for rows,packet in ((cdr_rows,cdr),(uart_rows,uart)):
    cursor=0
    for r in rows:
        assert int(r[1].split('–')[0])==cursor
        cursor+=r[3]
    assert cursor==len(packet)
for name,cdr_start,uart_start in zip(VECTORS,(20,32,44,64,76),(18,30,42,59,71)):
    assert struct.unpack_from('<3f',cdr,cdr_start)==tuple(getattr(msg,name))
    assert struct.unpack_from('<3f',uart,uart_start)==tuple(getattr(msg,name))
assert struct.unpack_from('<f',cdr,56)[0]==struct.unpack_from('<f',uart,54)[0]==msg.task_yaw
assert cdr[60]==uart[58]==msg.self_check_status
assert struct.unpack_from('<f',cdr,88)[0]==struct.unpack_from('<f',uart,83)[0]==msg.sensor_yaw
assert struct.unpack_from('<I',uart,87)[0]==zlib.crc32(uart[:87]) & 0xffffffff

definition_rows=[
 ['std_msgs/Header','header','ROS publication time and coordinate frame','time + string','Metadata supplied by ROS publisher'],
 ['float32[3]','sensor_position','Left-camera optical-center position','meters','[0]=x, [1]=y, [2]=z in header.frame_id'],
 ['float32[3]','sensor_velocity','Left-camera linear velocity','m/s','[0]=vx, [1]=vy, [2]=vz in header.frame_id'],
 ['float32[3]','task_position','Manual task position','meters','Echoed from accepted /uav/task_goal; launch parameters provide defaults'],
 ['float32','task_yaw','Manual task heading','radians','Yaw about positive world Z; input PoseStamped quaternion is converted to yaw'],
 ['uint8','self_check_status','Publisher readiness','0 or 1','0 = not ready/failure; 1 = ready; see ModeNotes'],
 ['float32[3]','trajectory_position','Current planned target position','meters','SLAM-only: unavailable, encoded as [0,0,0]'],
 ['float32[3]','trajectory_velocity','Current planned target velocity','m/s','SLAM-only: unavailable, encoded as [0,0,0]'],
 ['float32','sensor_yaw','Measured left-camera viewing heading','radians','atan2((R_map_camera*[0,0,1]).y, (R_map_camera*[0,0,1]).x); held on loss/undefined vertical heading, check status'],
]
overview=[
 ['Document date',DOCUMENT_DATE,'RobotState UART interface contract; hardware/physical reception status is recorded separately from packet format.'],
 ['Client-facing interface',f'Onboard {UART_NAME}, Orange Pi 5 Plus','The primary client packet table is UART_91; ROS_CDR_92 describes internal ROS serialization.'],
 ['Configured sender port',SERIAL_DEVICE,'Selected from config/uart.yaml; see HardwarePort for the actual controller/device status.'],
 ['Physical connector',f'40-pin header: TX pin {UART_INFO["tx"]}, RX pin {UART_INFO["rx"]}, GND pin 6','Cross TX/RX and join ground; adapter TXD must be verified as 3.3 V logic before connection. Power pins remain unconnected to Orange Pi.'],
 ['ROS topic','/uav/robot_state','Type: robot_interfaces/msg/RobotState; this is a custom aggregate using valid ROS 2 message syntax.'],
 ['Nominal publication','50 Hz','Latest-state snapshots; this does not imply 50 new SLAM measurements per second. SLAM-only launch defaults to 10 tracking frames/s.'],
 ['Port¹ / COBID','Port¹ = configured UART sender endpoint; COBID is not applicable',f'{SERIAL_DEVICE}¹ is the selected hardware port; a running sender and CRC-valid NX reception are separate checks. No CAN/CANopen/MVB identifier is assigned.'],
 ['Bit¹','Bit offset within the first byte of the listed field','All data fields start at bit 0. No application field is bit-packed; multi-byte values use little-endian encoding.'],
 ['Size','Bytes, not bits','float32 = 4 bytes; float32[3] = 12 bytes; IEEE-754 binary32.'],
 ['ROS message definition','RobotState.msg','CDR encapsulation, string length, and CDR padding are generated serialization details, not .msg fields.'],
 ['ROS CDR example','92 bytes for frame_id=map','Includes 4-byte CDR encapsulation; excludes DDS/RTPS, UDP/IP and link-layer headers.'],
 ['ROS CDR prefix','00 01 00 00','Valid classic CDR little-endian representation with zero options. DDS must generate this to match the actual representation.'],
 ['UART packet example','91 bytes for frame_id=map','Float32 + measured sensor_yaw; no separate version, reserved flags, or payload-length field. All source ROS fields are retained.'],
 ['UART sync','A5 5B','Two-byte synchronization marker identifies the yaw layout, followed immediately by the sequence counter.'],
 ['UART physical settings','115200 baud, 8 data bits, no parity, 1 stop bit','No hardware/software flow control. UART wire rate is about 45500 bit/s at 50 x 91-byte packets/s.'],
 ['Variable frame ID','Let N be the UTF-8 frame_id byte count','Packet = 88+N bytes; length comes from frame_id_length at byte 14. Numeric field and CRC offsets shift by N-3 versus UART_91.'],
 ['CRC algorithm','CRC-32/ISO-HDLC (IEEE CRC-32)','Polynomial 0x04C11DB7, reflected form 0xEDB88320; init/xorout 0xFFFFFFFF; reflected input/output. zlib.crc32 is authoritative for this implementation.'],
 ['CRC check vector','ASCII 123456789 -> 0xCBF43926','CRC covers sync, sequence, timestamp, frame ID length/data and all numeric fields.'],
 ['Receiver watchdog','0.5 seconds without a new CRC-valid packet by default','Arrival-time watchdog; it does not require synchronized sender/receiver clocks. Duplicate sequence numbers do not refresh it.'],
 ['Link status vs SLAM readiness','/uav/serial_link_ok versus RobotState.self_check_status','A working serial connection can carry self_check_status=0. Serial link status is a separate Bool topic on the receiver.'],
 ['Clock interpretation','Source ROS publication time is preserved','Receiver emits one failure message on timeout/disconnect retaining the last position and original timestamp, with self_check_status=0 and velocities zero.'],
 ['Deployment compatibility','Rebuild RobotState publishers/ROS consumers and deploy both UART endpoints','RobotState.msg adds float32 sensor_yaw. Older A5 5A (87 bytes) and URS1 packets are rejected; old receiver archives do not decode this layout.'],
 ['Client parser contract','Parse the A5 5B RobotState float32 + sensor_yaw packet','The serial packet begins A5 5B; 00 01 00 00 belongs to ROS CDR and is not the UART packet header.'],
 ['Yaw extension','87 -> 91 bytes for map','Append sensor_yaw at byte 83; CRC moves from 83 to 87. Previous application field offsets are preserved. Sync changes A5 5A -> A5 5B.'],
 ['Coordinate interpretation','All positions/velocities are expressed in header.frame_id (map by default)','sensor_position is the left camera, not automatically the body center. Map origin and scale come from SLAM/calibration, not geodetic ground truth.'],
 ['Trajectory validity','No separate trajectory_valid field exists','SLAM-only trajectory arrays are zero. Bridge readiness can be true while it is holding due to no valid planner command.'],
]
mode_rows=[
 ['Owner','orbslam3_decxin_node','uav_super_bridge_node','Use only one RobotState publisher for a running pipeline.'],
 ['Entry point','slam_telemetry.launch.py or direct SLAM','bridge.launch.py / pcd_simulation.launch.py','Full planning launch disables RobotState publication inside SLAM to avoid duplicates.'],
 ['self_check_status=1','Tracking OK, finite recent pose, defined camera heading, continuity checks; IMU initialized when enabled','Map/prior readiness and alignment, fresh pose and defined sensor heading; fresh cloud/external check when configured','This byte does not certify full vehicle hardware or authorize flight. SI fake test mode can bypass gravity initialization.'],
 ['Default pose freshness','0.5 s in direct SLAM telemetry','Configuration-dependent; live online.yaml uses 2.0 s','No single universal timeout is encoded in RobotState.'],
 ['sensor_position after loss','Last known position; zero before any pose exists','Last known position; zero before any pose exists','A zero position can also be a legitimate map origin; evaluate validity/status.'],
 ['sensor_velocity','Finite difference of accepted camera poses; zero when SLAM state is not fresh/ready','Derived from poses or selected odometry; zero when pose reception is stale','In bridge mode an aggregate cloud/self-check failure can coexist with a fresh nonzero sensor velocity.'],
 ['sensor_yaw','Left optical +Z viewing direction projected into map XY','sensor_forward_axis: z for optical sensor_frame names, x for body frames by default','Radians, [-pi, pi], +X=0, +Y=+pi/2; hold last yaw and status 0 when horizontal heading is undefined. Local map heading can change on resets/alignment.'],
 ['task_position / task_yaw','Manual goal; defaults [0,0,0] and 0','Manual goal; defaults from online/simulation YAML','A decoded task echo is not an acknowledgement that a plan exists.'],
 ['trajectory_position','[0,0,0], unavailable','Planner target when ready and command valid; otherwise hold at latest sensor position','Origin/frame is the selected planner command reference; configured camera/body offsets must be interpreted consistently.'],
 ['trajectory_velocity','[0,0,0], unavailable','Planned velocity when target usable; otherwise [0,0,0]','All velocity vectors are expressed in the world/map axes.'],
 ['header.stamp','Publication time of snapshot','Publication time of snapshot','It is not the acquisition time of the latest SLAM pose. UART receiver preserves the source time.'],
]

example_rows=[['Synthetic test only','Values below are deterministic parser test data, not a real UAV state.']]
example_rows += [[name,json.dumps(value,ensure_ascii=False)] for name,value in decoded.items()]
example_rows += [['ROS CDR length',len(cdr)],['ROS CDR hex',cdr.hex(' ')],['UART packet length',len(uart)],['UART packet hex',uart.hex(' ')],
                 ['UART CRC32 hex',f'0x{zlib.crc32(uart[:-4]) & 0xffffffff:08X}']]
sources_rows=[
 ['ROS .msg file format','https://design.ros2.org/articles/legacy_interface_definition.html','Fixed-size float32[3] is valid ROS interface syntax.'],
 ['OMG DDSI-RTPS 2.5','https://www.omg.org/spec/DDSI-RTPS/2.5/PDF#page=199','Sections 10.2 and 10.7; actual 00 01 / options 0000 bytes shown on PDF page 204.'],
 ['Python zlib CRC32','https://docs.python.org/3/library/zlib.html#zlib.crc32','The UART implementation uses zlib.crc32, masked to 32 bits.'],
 ['Orange Pi 5 Plus manufacturer UART table','https://www.orangepi.org/orangepiwiki/index.php/Orange_Pi_5_Plus',f'Physical header {UART_NAME}: TX pin {UART_INFO["tx"]}, RX pin {UART_INFO["rx"]}; 3.3 V GPIO.'],
]
source_files=['src/robot_interfaces/msg/RobotState.msg','src/robot_interfaces/include/robot_interfaces/robot_state_telemetry.hpp',
              'src/robot_interfaces/include/robot_interfaces/camera_yaw.hpp',
              'src/orbslam3_decxin/include/orbslam3_decxin/robot_state_telemetry.hpp','orb_slam3_si/src/stereo_node.cpp',
              'src/uav_super_bridge/src/uav_super_bridge_node.cpp','src/uav_super_bridge/scripts/robot_state_serial_protocol.py',
              'src/uav_super_bridge/scripts/robot_state_serial_node.py','tools/read_robot_state_serial.py',
              'src/uav_super_bridge/config/uart.yaml','tools/configure_uav_uart.py']
for name in source_files:sources_rows.append([name,'SHA256 '+hashlib.sha256((ROOT/name).read_bytes()).hexdigest(),'Current local implementation reviewed for this document.'])

audit_path=ROOT/'output_decxin'/AUDIT_DIRECTORY/'hardware_report.json'
audit=json.loads(audit_path.read_text()) if audit_path.exists() else None
hardware_rows=[
 ['Sender board','Orange Pi 5 Plus / Rockchip RK3588','Actual board, Ubuntu 22.04; not a simulated device.'],
 ['Selected physical interface',f'Onboard {UART_NAME}, 40-pin header','A real controller on this board; live state is listed below.'],
 ['Linux endpoint',SERIAL_DEVICE,'Selected by config/uart.yaml; current observed status is listed below.'],
 ['TX pin',f'Physical pin {UART_INFO["tx"]}','Orange Pi TX -> adapter RXD.'],
 ['RX pin',f'Physical pin {UART_INFO["rx"]}','Adapter TXD -> Orange Pi RX after confirming 3.3 V logic; kept for future incoming packets.'],
 ['Ground','Physical pin 6','Sender GND -> receiver GND.'],
 ['Electrical level','3.3 V TTL','Do not connect VCC, 5 V logic, or RS-232 voltage.'],
 ['Baud rate',115200,'Both devices must match.'],
 ['Character format','8N1','8 data bits, no parity, 1 stop bit.'],
 ['Flow control','None','No RTS/CTS, no XON/XOFF, no DSR/DTR.'],
 ['Traffic direction','Full-duplex wiring; RobotState software currently Orange Pi -> NX','Incoming state/target protocol is not yet defined or implemented; keep compatible RX/TXD wiring for later.'],
 ['ROS source','/uav/robot_state','Publisher is SLAM in slam_telemetry.launch.py; serial sender is a separate process.'],
 ['Serial protocol','Fixed float32, little endian','Project-specific framing; no version field, reserved flags, redundant length, or ROS CDR encapsulation.'],
 ['Packet sync','A5 5B','2-byte sync marker identifies the yaw layout; the sequence counter follows immediately.'],
 ['Packet size / rate','91 bytes / at most 50 packets per second','For frame_id=map; 45500 bit/s including UART start/stop bits.'],
 ['Error detection','CRC-32/ISO-HDLC','Reject invalid CRC; sequence and a 0.5 s arrival watchdog detect gaps/stale link.'],
 ['Shared configuration','src/uav_super_bridge/config/uart.yaml','Both launchers read this file; CLI overrides are optional.'],
 ['Activation if needed',f'sudo python3 tools/configure_uav_uart.py --uart {UART_NUMBER} --apply; reboot manually','Do not repeat activation when the live controller is already enabled; default script invocation only inspects/validates offline.'],
 ['NX adapter','User-reported 1a86:7523 QinHeng HL-340, Bus 001','USB detection on the NX was reported by the user; it is not proof of valid telemetry reception.'],
 ['NX OS endpoint','Discover on NX using python3 -m serial.tools.list_ports -v 1A86:7523','The USB bus number is not a TTY path. No guessed /dev/ttyUSB0 is assigned.'],
 ['Jumper / logic check','Adapter was reported with a removable cap between pins labeled 5V and 3.3V','Keep disconnected while verifying this board pinout. Do not power a direct short of distinct supply rails; confirm TXD logic before connecting Orange Pi RX.'],
 ['Physical link verification','Pending NX CRC-valid decoder output','No physical transmission test was performed during this inspection.'],
]
if audit:
    hardware_rows += [
      ['Inspection UTC',audit['inspected_utc'],'Snapshot; rerun tools/configure_uav_uart.py after hardware/boot changes.'],
      ['Running kernel',audit['kernel'],'Live /proc/device-tree and /sys/class/tty inspected.'],
      [f'Current {UART_NAME} state',audit['current_device_tree_status'],f"{SERIAL_DEVICE} exists: {audit['current_device_exists']}."],
      ['Serial sender processes seen',len(audit['telemetry_sender_processes_seen']),'No claim of active transmission unless a sender is running and the hardware link is verified.'],
      ['Offline overlay validation',str(audit['offline_overlay_validated']),f'Installed {UART_NAME} overlay merged with existing overlays; selected UART pinmux and I2C4 preservation verified.'],
      ['New boot changes applied by this inspection',str(audit['boot_configuration_applied']),'False means this inspection did not write boot settings; it does not mean an already enabled UART is disabled.'],
    ]
    for port in audit['existing_ports']:
        detail=('Selected RobotState hardware port.' if port['device']==SERIAL_DEVICE else
                'FIQ debug console; not selected for telemetry.' if port['device']=='/dev/ttyFIQ0' else
                'Other existing UART; not the selected telemetry endpoint.')
        hardware_rows.append(['Existing '+port['device'],port['sysfs_device'],detail])
    for header_uart in audit['header_uarts']:
        hardware_rows.append([header_uart['controller']+' physical header',f"TX pin {header_uart['tx_physical_pin']}; RX pin {header_uart['rx_physical_pin']}",
                              f"Current state: {header_uart['current_device_tree_status']}; endpoint after enablement: {header_uart['device_after_enablement']}."])
    sources_rows.append([str(audit_path.relative_to(ROOT)),'SHA256 '+hashlib.sha256(audit_path.read_bytes()).hexdigest(),'Actual hardware inspection and offline overlay validation; no physical transmission test.'])

tables=[
 ('Overview','Current RobotState communication contract',['Item','Value','Explanation'],overview),
 ('HardwarePort','Actual Orange Pi UART port, wiring, settings, and activation status',['Item','Setting / observed value','Status / explanation'],hardware_rows),
 ('UART_91',f'Client UART packet: float32 + sensor_yaw, map, 91 bytes; {UART_NAME}',UART_HEADERS,uart_rows),
 ('ROSDefinition','Application message fields; metadata bytes are not .msg fields',['ROS Type','VariableName','Description','Units / shape','AdditionalDescription'],definition_rows),
 ('ModeNotes','Readiness and target interpretation depend on publisher mode',['Field / condition','SLAM-only','Planning bridge / simulation','AdditionalDescription'],mode_rows),
 ('ROS_CDR_92','ROS serialization reference: little-endian, map, 92 bytes; not the UART packet',HEADERS,cdr_rows),
 ('TestVector','Synthetic parser test vectors',['VariableName','Value'],example_rows),
 ('Sources','Standards and implementation provenance',['Source','Link / SHA256','Description'],sources_rows),
]

for name,title,headers,rows in tables:
    with (OUT/(name+'.csv')).open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.writer(f);writer.writerow(headers);writer.writerows(rows)
(OUT/'RobotState.msg').write_text((ROOT/'src/robot_interfaces/msg/RobotState.msg').read_text())
(OUT/'example_ros_cdr.bin').write_bytes(cdr)
(OUT/'example_uart.bin').write_bytes(uart)
(OUT/'example_values.json').write_text(json.dumps(decoded,indent=2)+'\n')
(OUT/'example_ros_cdr.hex').write_text(cdr.hex(' ')+'\n')
(OUT/'example_uart.hex').write_text(uart.hex(' ')+'\n')

# Minimal standards-based XLSX writer (OOXML); no extra packages to install.
NS='http://schemas.openxmlformats.org/spreadsheetml/2006/main'
REL='http://schemas.openxmlformats.org/officeDocument/2006/relationships'
ET.register_namespace('',NS)
def element(tag,attrs=None):return ET.Element('{'+NS+'}'+tag,attrs or {})
def child(parent,tag,attrs=None):return ET.SubElement(parent,'{'+NS+'}'+tag,attrs or {})
def column(index):
    out=''
    while index:index,remainder=divmod(index-1,26);out=chr(65+remainder)+out
    return out
def xml(root):return ET.tostring(root,encoding='utf-8',xml_declaration=True)

styles=element('styleSheet')
fonts=child(styles,'fonts',{'count':'3'})
for size,bold,color in ((11,False,'FF172B4D'),(11,True,'FFFFFFFF'),(15,True,'FF17365D')):
    font=child(fonts,'font');child(font,'sz',{'val':str(size)});child(font,'name',{'val':'Calibri'});child(font,'color',{'rgb':color})
    if bold:child(font,'b')
fills=child(styles,'fills',{'count':'4'})
for pattern,color in (('none',None),('gray125',None),('solid','FF17365D'),('solid','FFEAF1F8')):
    fill=child(fills,'fill');p=child(fill,'patternFill',{'patternType':pattern})
    if color:child(p,'fgColor',{'rgb':color});child(p,'bgColor',{'indexed':'64'})
borders=child(styles,'borders',{'count':'1'});border=child(borders,'border')
for side in ('left','right','top','bottom','diagonal'):child(border,side)
sxfs=child(styles,'cellStyleXfs',{'count':'1'});child(sxfs,'xf',{'numFmtId':'0','fontId':'0','fillId':'0','borderId':'0'})
xfs=child(styles,'cellXfs',{'count':'4'})
for font,fill in ((0,0),(1,2),(0,3),(2,0)):
    xf=child(xfs,'xf',{'numFmtId':'0','fontId':str(font),'fillId':str(fill),'borderId':'0','xfId':'0','applyAlignment':'1'})
    child(xf,'alignment',{'vertical':'top','wrapText':'1'})
cstyles=child(styles,'cellStyles',{'count':'1'});child(cstyles,'cellStyle',{'name':'Normal','xfId':'0','builtinId':'0'})

def sheet(title,headers,rows):
    root=element('worksheet');n=len(headers)
    child(root,'dimension',{'ref':f'A1:{column(n)}{len(rows)+3}'})
    views=child(root,'sheetViews');view=child(views,'sheetView',{'workbookViewId':'0'})
    child(view,'pane',{'ySplit':'3','topLeftCell':'A4','activePane':'bottomLeft','state':'frozen'})
    child(root,'sheetFormatPr',{'defaultRowHeight':'18'})
    cols=child(root,'cols')
    widths=([17,12,9,14,25,29,40,68] if n==8 else [35]+[60]*(n-1))
    for i,width in enumerate(widths,1):child(cols,'col',{'min':str(i),'max':str(i),'width':str(width),'customWidth':'1'})
    data=child(root,'sheetData')
    subtitle=('Actual Orange Pi inspection; NX adapter detection is user-reported; CRC-valid physical reception remains unverified.' if title.startswith('Actual Orange Pi')
              else f'Port¹: {SERIAL_DEVICE}; see HardwarePort for live state. Offsets use frame_id=map; no CDR on UART.' if title.startswith('Client UART')
              else f'Zero-based byte offsets; map example; generated from verified serializers on {DOCUMENT_DATE}.')
    all_rows=[[title],[subtitle],headers,*rows]
    for rindex,values in enumerate(all_rows,1):
        height=32 if rindex==1 else 30 if rindex==3 else 76 if n==8 else 92
        if rindex==2:height=30
        r=child(data,'row',{'r':str(rindex),'ht':str(height),'customHeight':'1'})
        for cindex,value in enumerate(values,1):
            style=3 if rindex==1 else 1 if rindex==3 else 2 if rindex>3 and rindex%2==0 else 0
            c=child(r,'c',{'r':f'{column(cindex)}{rindex}','s':str(style),'t':'n' if isinstance(value,(int,float)) else 'inlineStr'})
            if isinstance(value,(int,float)):
                child(c,'v').text=str(value)
            else:
                text=child(child(c,'is'),'t');text.text=str(value);text.set('{http://www.w3.org/XML/1998/namespace}space','preserve')
    child(root,'autoFilter',{'ref':f'A3:{column(n)}{len(rows)+3}'})
    merges=child(root,'mergeCells',{'count':'2'})
    for rindex in (1,2):child(merges,'mergeCell',{'ref':f'A{rindex}:{column(n)}{rindex}'})
    child(root,'pageMargins',{'left':'0.25','right':'0.25','top':'0.5','bottom':'0.5','header':'0.2','footer':'0.2'})
    child(root,'pageSetup',{'paperSize':'9','orientation':'landscape','fitToWidth':'1','fitToHeight':'0'})
    return xml(root)

workbook=element('workbook');sheets=child(workbook,'sheets')
for i,(name,*_) in enumerate(tables,1):child(sheets,'sheet',{'name':name,'sheetId':str(i),'{'+REL+'}id':f'rId{i}'})
package_ns='http://schemas.openxmlformats.org/package/2006/relationships'
def rels(items):
    root=ET.Element('Relationships',{'xmlns':package_ns})
    for rid,kind,target in items:ET.SubElement(root,'Relationship',{'Id':rid,'Type':REL+'/'+kind,'Target':target})
    return xml(root)
types=ET.Element('Types',{'xmlns':'http://schemas.openxmlformats.org/package/2006/content-types'})
for extension,ctype in (('rels','application/vnd.openxmlformats-package.relationships+xml'),('xml','application/xml')):
    ET.SubElement(types,'Default',{'Extension':extension,'ContentType':ctype})
parts=[('/xl/workbook.xml','application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml'),
       ('/xl/styles.xml','application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml')]
parts += [(f'/xl/worksheets/sheet{i}.xml','application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml') for i in range(1,len(tables)+1)]
for name,ctype in parts:ET.SubElement(types,'Override',{'PartName':name,'ContentType':ctype})
path=OUT/'RobotState_Interface.xlsx'
with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED) as z:
    z.writestr('[Content_Types].xml',xml(types))
    z.writestr('_rels/.rels',rels([('rId1','officeDocument','xl/workbook.xml')]))
    z.writestr('xl/workbook.xml',xml(workbook));z.writestr('xl/styles.xml',xml(styles))
    links=[(f'rId{i}','worksheet',f'worksheets/sheet{i}.xml') for i in range(1,len(tables)+1)]
    links.append((f'rId{len(tables)+1}','styles','styles.xml'))
    z.writestr('xl/_rels/workbook.xml.rels',rels(links))
    for i,(_,title,headers,rows) in enumerate(tables,1):z.writestr(f'xl/worksheets/sheet{i}.xml',sheet(title,headers,rows))
with zipfile.ZipFile(path) as z:
    assert z.testzip() is None
    for name in z.namelist():ET.fromstring(z.read(name))
report={'passed':True,'cdr_bytes':len(cdr),'uart_bytes':len(uart),'uart_format':'float32','uart_sync_hex':MAGIC.hex(' ').upper(),
        'cdr_rows':len(cdr_rows),'uart_rows':len(uart_rows),'workbook_sheets':[t[0] for t in tables],
        'checks':['actual_ros_serialization','ROS_deserialization_round_trip','UART_decode_round_trip',
                  'contiguous_offset_coverage','all_XYZ_offsets','yaw_status_offsets','CRC32','XLSX_ZIP_XML_integrity'],
        'files':sorted(p.name for p in OUT.iterdir())}
(OUT/'verification.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
