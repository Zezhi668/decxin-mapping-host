import csv
import json
import math
from pathlib import Path
import tempfile
import unittest
import numpy as np
from apply_imu_calibration import apply_calibration,write_settings,read_settings,sha256,ACCEL_FACTOR,GYRO_FACTOR

class ApplyCalibrationTest(unittest.TestCase):
    def fixture(self,root):
        src=root/"parent";src.mkdir()
        for eye in ["left","right"]:
            (src/eye).mkdir();(src/eye/"1000000000.png").write_bytes(b"immutable image")
        old={"Camera.width":640,"Camera.height":512,"Camera.fx":422.,"Camera.timeshift":.009455752323162083,
             "LEFT.R":np.eye(3),"Tbc":np.eye(4,dtype=np.float32),"IMU.NoiseGyro":.0004,"IMU.GyroWalk":.000004,
             "IMU.NoiseAcc":.006,"IMU.AccWalk":.0002}
        write_settings(src/"source_calibration.yaml",old)
        write_settings(src/"orbslam3.yaml",{"File.version":"1.0","Camera.fps":30,"IMU.T_b_c1":old["Tbc"]})
        (src/"stereo.csv").write_text("stamp_ns,left,right,raw_stamp_ns\n1009455752,left/1000000000.png,right/1000000000.png,1000000000\n")
        acc=(4000/32768)*.001*9.80665
        (src/"imu.csv").write_text(f"stamp_ns,gx,gy,gz,ax,ay,az\n990000000,{math.radians(.035*17)},0,0,{acc*3},0,0\n1020000000,0,0,0,0,{acc*4},0\n")
        camera={"width":640,"height":512,"K":[[422.,0,320],[0,422.,256],[0,0,1]],"bf":28.,"baseline_m":28/422,"cx_difference":0.,"camera_timeshift_s":old["Camera.timeshift"]}
        (src/"export_manifest.json").write_text(json.dumps({"bag":"original-recording","imu_samples":2,"stereo_pairs":1,"camera":camera,
            "imu_correction":{"gyro_multiplier":GYRO_FACTOR,"acceleration_multiplier":1.,"timestamps_changed":False,"corrected_imu_sha256":sha256(src/"imu.csv")}}))
        new=dict(old);new["Camera.timeshift"]=.008476430611265733;new["Tbc"]=old["Tbc"].copy();new["Tbc"][0,3]=.01
        candidate=root/"candidate.yaml";write_settings(candidate,new)
        report=root/"candidate.json";report.write_text(json.dumps({"completed_fit":True,"kalibr_fit_exit_status":0,"native_settings_sha256":sha256(candidate),"visual_intrinsics_rectification_baseline_unchanged":True}))
        return src,candidate,report

    def test_preserves_images_gyro_raw_clock_and_corrects_exactly_once(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);src,candidate,report=self.fixture(root);before={p.name:p.read_bytes() for p in src.iterdir() if p.is_file()}
            out=root/"new";r=apply_calibration(src,out,candidate,report)
            with (out/"stereo.csv").open() as stream:rows=list(csv.DictReader(stream))
            self.assertEqual(rows[0]["stamp_ns"],"1008476431");self.assertEqual(rows[0]["raw_stamp_ns"],"1000000000")
            old=list(csv.reader((src/"imu.csv").read_text().splitlines()));new=list(csv.reader((out/"imu.csv").read_text().splitlines()))
            self.assertEqual(new[1][:4],old[1][:4]);self.assertAlmostEqual(float(new[1][4]),float(old[1][4])*ACCEL_FACTOR)
            self.assertEqual((out/"left").resolve(),(src/"left").resolve())
            self.assertEqual(r["stereo_stamp_delta_ns"],-979321);self.assertEqual(read_settings(out/"orbslam3.yaml")["Camera.fps"],30)
            self.assertEqual(before,{p.name:p.read_bytes() for p in src.iterdir() if p.is_file()})
            with self.assertRaisesRegex(ValueError,"already applied"):apply_calibration(out,root/"twice",candidate,report)
            self.assertFalse((root/"twice").exists())

    def test_rejects_visual_calibration_change_even_when_report_claims_unchanged(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);src,candidate,report=self.fixture(root);s=read_settings(candidate);s["Camera.fx"]=450.;write_settings(candidate,s)
            r=json.loads(report.read_text());r["native_settings_sha256"]=sha256(candidate);report.write_text(json.dumps(r))
            with self.assertRaisesRegex(ValueError,"visual or unrelated"):apply_calibration(src,root/"new",candidate,report)
            self.assertFalse((root/"new").exists())

    def test_rejects_parent_shift_or_imu_hash_inconsistency(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);src,candidate,report=self.fixture(root)
            p=src/"stereo.csv";p.write_text(p.read_text().replace("1009455752","1009455753"))
            with self.assertRaisesRegex(ValueError,"shift inconsistent"):apply_calibration(src,root/"new",candidate,report)
            p=src/"imu.csv";p.write_text(p.read_text()+"\n")
            with self.assertRaisesRegex(ValueError,"verified gyro-only"):apply_calibration(src,root/"new",candidate,report)
            self.assertFalse((root/"new").exists())

if __name__=="__main__":unittest.main()
