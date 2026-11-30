#!/usr/bin/env python3
"""Summarize a DECXIN Photo-SLAM run without treating rendering as localization."""
import argparse
import csv
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    args = parser.parse_args()
    with (args.run/'TrackingHealth.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    native = json.loads((args.run/'NativeMaps.json').read_text())
    status = json.loads((args.run/'RunStatus.json').read_text())
    generations = sorted({(int(r['map_id']), int(r['init_kf_id'])) for r in rows})
    largest = max(native['maps'], key=lambda m:m['keyframes'], default=None)
    valid_stamps = [int(r['stamp_ns']) for r in rows if r['state']=='2']
    duration = (int(rows[-1]['stamp_ns'])-int(rows[0]['stamp_ns']))/1e9 if rows else 0
    ply_files = sorted(args.run.glob('*_shutdown/ply/point_cloud/iteration_*/point_cloud.ply'))
    # Keep all candidate paths visible if upstream changes its output filename.
    if not ply_files:
        ply_files = sorted(args.run.glob('*_shutdown/ply/**/point_cloud.ply'))
    report = {'frames': len(rows), 'sensor_duration_s': duration,
              'tracking_ok_frames': len(valid_stamps),
              'tracking_ok_fraction': len(valid_stamps)/len(rows) if rows else 0,
              'largest_gap_between_tracking_ok_s': max(((b-a)/1e9 for a,b in zip(valid_stamps,valid_stamps[1:])), default=None),
              'seen_map_generations': generations, 'surviving_maps': native['maps'],
              'largest_map': largest, 'run_status': status,
              'gaussian_ply_files': [str(p) for p in ply_files],
              'atlas_exists': (args.run/'Map.osa').is_file(),
              'single_surviving_map': len(native['maps'])==1,
              'local_origin_and_heading_assigned': False,
              'independent_accuracy_measurement': False}
    (args.run/'Review.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
