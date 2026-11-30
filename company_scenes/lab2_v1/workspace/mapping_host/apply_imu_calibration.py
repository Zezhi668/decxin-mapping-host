#!/usr/bin/env python3
"""Create a new calibrated export from a verified gyro-only corrected export."""
from __future__ import annotations
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import shutil

import cv2
import numpy as np

ACCEL_FACTOR=.122/(4000/32768)
GYRO_FACTOR=.035/(1000/32768)
NOISE_KEYS=("IMU.NoiseGyro","IMU.GyroWalk","IMU.NoiseAcc","IMU.AccWalk")

def sha256(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read_settings(path):
    fs=cv2.FileStorage(str(path),cv2.FILE_STORAGE_READ)
    if not fs.isOpened():raise ValueError("Cannot read settings")
    try:
        values={}
        for key in fs.root().keys():
            n=fs.getNode(key)
            values[key]=n.mat() if n.isMap() else n.string() if n.isString() else int(n.real()) if n.isInt() else float(n.real())
        return values
    finally:fs.release()

def write_settings(path,values):
    lines=["%YAML:1.0","---"]
    for key,value in values.items():
        if isinstance(value,np.ndarray):
            lines.extend([key+": !!opencv-matrix",f"   rows: {value.shape[0]}",f"   cols: {value.shape[1]}",
                          "   dt: "+("f" if value.dtype==np.float32 else "d"),"   data: "+json.dumps(value.ravel().astype(float).tolist())])
        else:lines.append(key+": "+json.dumps(value))
    Path(path).write_text("\n".join(lines)+"\n")

def csv_bytes(rows):
    text=io.StringIO(newline="");csv.writer(text).writerows(rows);return text.getvalue().encode()

def apply_calibration(source,output,candidate,calibration_report):
    source=Path(source).resolve();output=Path(output).absolute();candidate=Path(candidate).resolve();calibration_report=Path(calibration_report).resolve()
    if output.exists():raise ValueError("Output must be new")
    manifest=json.loads((source/"export_manifest.json").read_text())
    if "calibration_update" in manifest or (source/"CalibrationUpdate.json").exists():raise ValueError("Calibration already applied")
    parent=manifest.get("imu_correction",{})
    if (not math.isclose(parent.get("gyro_multiplier",0),GYRO_FACTOR,abs_tol=1e-12)
            or parent.get("acceleration_multiplier")!=1. or parent.get("timestamps_changed") is not False
            or parent.get("corrected_imu_sha256")!=sha256(source/"imu.csv")):
        raise ValueError("Require verified gyro-only corrected parent with unchanged acceleration and timestamps")
    report=json.loads(calibration_report.read_text())
    if (report.get("completed_fit") is not True or report.get("kalibr_fit_exit_status")!=0
            or report.get("native_settings_sha256")!=sha256(candidate)
            or report.get("visual_intrinsics_rectification_baseline_unchanged") is not True):
        raise ValueError("Candidate calibration lacks completed fit/hash verification")
    old=read_settings(source/"source_calibration.yaml");new=read_settings(candidate)
    allowed={"Tbc","Camera.timeshift",*NOISE_KEYS}
    if old.keys()!=new.keys():raise ValueError("Candidate settings keys changed")
    for key in old:
        if key not in allowed and not np.array_equal(np.asarray(old[key]),np.asarray(new[key])):
            raise ValueError("Candidate changes visual or unrelated setting: "+key)
    T=new["Tbc"]
    if (T.shape!=(4,4) or not np.isfinite(T).all() or not np.allclose(T[3],[0,0,0,1])
            or not np.allclose(T[:3,:3].T@T[:3,:3],np.eye(3),atol=1e-6) or abs(np.linalg.det(T[:3,:3])-1)>1e-6):
        raise ValueError("Invalid camera-to-body transform")
    old_shift=int(round(old["Camera.timeshift"]*1e9));new_shift=int(round(new["Camera.timeshift"]*1e9))
    files=("imu.csv","stereo.csv","source_calibration.yaml","orbslam3.yaml")
    hashes={name:sha256(source/name) for name in files}
    imus=list(csv.reader((source/"imu.csv").read_text().splitlines()))
    if not imus or imus[0]!=["stamp_ns","gx","gy","gz","ax","ay","az"]:raise ValueError("Unexpected IMU columns")
    last=None;max_acc_error=0.
    for row in imus[1:]:
        if len(row)!=7 or not all(math.isfinite(float(x)) for x in row[1:]):raise ValueError("Invalid IMU row")
        stamp=int(row[0])
        if last is not None and stamp<=last:raise ValueError("IMU time not increasing")
        last=stamp
        for i in range(1,4):
            n=float(row[i])/(.035*math.pi/180)
            if abs(n-round(n))>.01 or abs(n)>32768.01:raise ValueError("Parent gyro not on ST count grid")
        for i in range(4,7):
            n=float(row[i])/((4000/32768)*.001*9.80665);max_acc_error=max(max_acc_error,abs(n-round(n)))
            if abs(n-round(n))>.01 or abs(n)>32768.01:raise ValueError("Acceleration already corrected or invalid legacy count grid")
            row[i]=format(float(row[i])*ACCEL_FACTOR,".17g")
    if len(imus)-1!=manifest.get("imu_samples"):raise ValueError("IMU count mismatch")
    with (source/"stereo.csv").open() as f:
        reader=csv.DictReader(f);columns=reader.fieldnames;frames=list(reader)
    if not columns or not {"stamp_ns","left","right","raw_stamp_ns"}<=set(columns):raise ValueError("Raw exposure timestamps required")
    identity=[];last=None
    for frame in frames:
        raw=int(frame["raw_stamp_ns"])
        if last is not None and raw<=last:raise ValueError("Exposure times not increasing")
        last=raw
        if int(frame["stamp_ns"])!=raw+old_shift:raise ValueError("Parent exposure shift inconsistent; refusing repeated correction")
        frame["stamp_ns"]=str(raw+new_shift)
        for eye in ("left","right"):
            path=Path(frame[eye]);resolved=(source/path).resolve()
            try:resolved.relative_to((source/eye).resolve())
            except ValueError:raise ValueError("Exposure image escapes its source directory")
            if path.is_absolute() or ".." in path.parts or not resolved.is_file():raise ValueError("Unsafe or missing exposure image")
        identity.append([raw,frame["left"],frame["right"]])
    if len(frames)!=manifest.get("stereo_pairs"):raise ValueError("Stereo count mismatch")
    data=csv_bytes(imus)
    stereo=io.StringIO(newline="");writer=csv.DictWriter(stereo,fieldnames=columns);writer.writeheader();writer.writerows(frames)
    visual={k:manifest["camera"][k] for k in ["width","height","K","bf","baseline_m","cx_difference"]}
    update={"schema_version":1,"source_export":str(source),"source_manifest_sha256":sha256(source/"export_manifest.json"),
            "source_files_sha256":hashes,"source_recording":manifest["bag"],
            "image_directories":{eye:str((source/eye).resolve()) for eye in ("left","right")},
            "images_changed":False,"image_filenames_changed":False,"imu_stamps_changed":False,
            "visual_camera_before":visual,"visual_camera_after":visual,
            "raw_exposure_index_sha256":hashlib.sha256(json.dumps(identity,separators=(",",":"),ensure_ascii=True).encode()).hexdigest(),
            "raw_exposure_index_format":"JSON list of [int raw_stamp_ns, original relative left string, original relative right string], source CSV order, separators comma/colon, ensure_ascii=True",
            "old_camera_timeshift_s":old["Camera.timeshift"],"new_camera_timeshift_s":new["Camera.timeshift"],
            "stereo_stamp_delta_ns":new_shift-old_shift,"acceleration_multiplier":ACCEL_FACTOR,"gyro_multiplier":1.,
            "cumulative_legacy_gyro_multiplier":GYRO_FACTOR,"candidate_calibration_sha256":sha256(candidate),
            "calibration_report_sha256":sha256(calibration_report),"fit_status_sha256":report.get("fit_status_sha256"),
            "input_correction_sha256":report.get("input_correction_sha256"),"corrected_imu_sha256":hashlib.sha256(data).hexdigest(),
            "maximum_legacy_acceleration_quantization_error_counts":max_acc_error,
            "parent_imu_correction_is_historical":True}
    host=read_settings(source/"orbslam3.yaml")
    host["IMU.T_b_c1"]=T
    for key in NOISE_KEYS:host[key]=new[key]
    output.mkdir(parents=True,exist_ok=False)
    (output/"imu.csv").write_bytes(data);(output/"stereo.csv").write_text(stereo.getvalue())
    shutil.copyfile(candidate,output/"source_calibration.yaml");shutil.copyfile(calibration_report,output/"calibration_data.json")
    write_settings(output/"orbslam3.yaml",host)
    for eye in ("left","right"):(output/eye).symlink_to(source/eye,target_is_directory=True)
    # Retain the verified gyro-only parent report explicitly as history. The
    # new current-IMU checksum and acceleration correction live in this update.
    manifest["calibration_update"]=update;manifest["settings_sha256"]=sha256(candidate)
    manifest["camera"]["camera_timeshift_s"]=new["Camera.timeshift"]
    manifest["stereo_clock"]="raw camera stamp + corrected Camera.timeshift; recomputed once from raw_stamp_ns"
    manifest["imu_units"]="gyro rad/s from ST .035 dps/LSB; acceleration m/s^2 from ST .122 mg/LSB; original IMU axes"
    (output/"CalibrationUpdate.json").write_text(json.dumps(update,indent=2)+"\n")
    (output/"export_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    if any(sha256(source/name)!=digest for name,digest in hashes.items()):raise ValueError("Parent changed during export")
    return update

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("source",type=Path);p.add_argument("output",type=Path)
    p.add_argument("--candidate",type=Path,required=True);p.add_argument("--calibration-report",type=Path,required=True)
    a=p.parse_args();print(json.dumps(apply_calibration(a.source,a.output,a.candidate,a.calibration_report),indent=2))
if __name__=="__main__":main()
