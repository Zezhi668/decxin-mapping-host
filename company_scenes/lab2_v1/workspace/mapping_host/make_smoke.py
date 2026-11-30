#!/usr/bin/env python3
"""Create a short, hard-linked test sequence from a completed DECXIN export."""
import argparse
import csv
import json
import os
from pathlib import Path
import shutil


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset',type=Path)
    parser.add_argument('--seconds',type=float,default=30.)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    if not 0 < args.seconds < float('inf'):
        parser.error('seconds must be finite and positive')
    with (args.dataset/'stereo.csv').open() as stream:
        reader=csv.DictReader(stream); columns=reader.fieldnames; rows=list(reader)
    end=int(rows[0]['stamp_ns'])+int(args.seconds*1e9)
    selected=[r for r in rows if int(r['stamp_ns'])<=end]
    if any(not (args.dataset/r[s]).is_file() for r in selected for s in ('left','right')):
        raise ValueError('Selected stereo images have not all transferred')
    args.output.mkdir(parents=True,exist_ok=False)
    for side in ('left','right'):
        (args.output/side).mkdir()
        for row in selected:
            os.link(args.dataset/row[side],args.output/row[side])
    with (args.output/'stereo.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=columns);writer.writeheader();writer.writerows(selected)
    with (args.dataset/'imu.csv').open() as stream:
        reader=csv.DictReader(stream);imu_columns=reader.fieldnames;imus=[]
        for row in reader:
            imus.append(row)
            if int(row['stamp_ns'])>int(selected[-1]['stamp_ns']):break
    with (args.output/'imu.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=imu_columns);writer.writeheader();writer.writerows(imus)
    for name in ('orbslam3.yaml','source_calibration.yaml'):
        shutil.copyfile(args.dataset/name,args.output/name)
    manifest=json.loads((args.dataset/'export_manifest.json').read_text())
    manifest.update(stereo_pairs=len(selected),imu_samples=len(imus),smoke_seconds=args.seconds,
                    parent_export=str(args.dataset.resolve()))
    (args.output/'export_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(f'Created {len(selected)} pairs and {len(imus)} IMU samples in {args.output}')


if __name__=='__main__':main()
