#!/usr/bin/env python3
"""Import frozen company SI keyframes into the existing fixed-pose GPU pipeline.

Run tools/decxin_dense_map.py export with ROS first. This CPU-only adapter reads
that export and its original completed SI run. It never runs a second frontend,
changes poses, declares training complete, or edits the source atlas/bag.
"""
import argparse
import csv
import json
from pathlib import Path
import re
import shutil
import sys
import tempfile

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'tools'))
from decxin_dense_map import calibration, digest, load_trajectory


def require(condition, message):
    if not condition:
        raise ValueError(message)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def inspect_si_run(si_run, map_id=None, init_kf_id=None):
    run = Path(si_run).resolve()
    if (run/'run/Alignment.json').is_file():
        run = run/'run'
    alignment = json.loads((run/'Alignment.json').read_text())
    require(alignment.get('tracking_mode') == 'stereo_inertial', 'Require a stereo_inertial SI reference')
    maps = alignment['maps']
    if map_id is None and init_kf_id is None:
        require(len(maps) == 1, 'Fragmented SI run: select --map-id and --init-kf-id explicitly')
        selected = maps[0]
    else:
        require(map_id is not None and init_kf_id is not None, 'Supply both map identifiers')
        matches = [m for m in maps if (m['map_id'], m['init_kf_id']) == (map_id, init_kf_id)]
        require(len(matches) == 1, 'Selected map identity is absent or ambiguous')
        selected = matches[0]
    require(selected.get('gravity_aligned') is True and selected.get('prior_aided') is False,
            'Selected native inertial map has not completed initialization')
    # In native stereo-inertial SI, the accepted alignment is identity. A
    # nonidentity rotation needs a consistently aligned atlas/pose ingest path.
    require(np.allclose(np.asarray(selected['rotation_map_visual']).reshape(3, 3), np.eye(3), atol=1e-7),
            'Expected native inertial coordinates; do not mix visual/aligned exports')
    mid, kid = selected['map_id'], selected['init_kf_id']
    stem = f'map_{mid}_{kid}'
    files = dict(atlas=run/'Map_visual.osa', trajectory=run/(stem+'_visual_KeyFrameTrajectory.txt'),
                 camera_trajectory=run/(stem+'_visual_CameraTrajectory.txt'),
                 cloud=run/(stem+'_visual.pcd'), settings=run/'settings.yaml',
                 alignment=run/'Alignment.json', health=run/'TrackingHealth.csv')
    if (run/'SI_RuntimeIdentity.json').is_file():
        files['runtime_identity'] = run/'SI_RuntimeIdentity.json'
    require(all(p.is_file() and p.stat().st_size > 0 for p in files.values()), 'Incomplete finalized SI run')
    return dict(run=run, files=files, stem=stem, map_id=mid, init_kf_id=kid,
                source_map_count=len(maps))


def inspect_inputs(si_run, exported, map_id=None, init_kf_id=None):
    checked = inspect_si_run(si_run, map_id, init_kf_id)
    exported = Path(exported).resolve()
    files = checked['files']
    mid, kid = checked['map_id'], checked['init_kf_id']
    source = json.loads((exported/'manifest.json').read_text())
    require(source.get('version') == 1 and source.get('pose_convention') == 'T_world_rectified_left_optical',
            'Unsupported SI keyframe export')
    require(source.get('trajectory_clock') == 'shifted', 'SI export must use shifted trajectory timestamps')
    require(source.get('frame_id') == f'visual_map_{mid}_{kid}', 'SI export frame/map identity mismatch')
    for key, name in [('atlas_sha256','atlas'), ('trajectory_sha256','trajectory'), ('settings_sha256','settings')]:
        require(source[key] == digest(files[name]), 'SI source changed or mixed: '+name)
    camera, _, _ = calibration(files['settings'])
    require(camera == source['camera'], 'Export camera differs from the SI run calibration')
    require(abs(camera['cx_difference']) < 1e-8,
            'This fixed-pose trainer requires equal rectified principal points')
    stamps, poses = load_trajectory(files['trajectory'])
    require(len(stamps) >= 4 and len(source['frames']) == len(stamps),
            'Require every final keyframe (export with stride 1 and no limit)')
    shift = round(camera['camera_timeshift_s']*1e9)
    images = []
    for stamp, pose, frame in zip(stamps, poses, source['frames']):
        raw = frame['raw_stamp_ns']
        require(isinstance(raw, int) and str(raw) == frame['key'], 'Invalid source image identity')
        require(frame['trajectory_stamp_ns'] == int(stamp) and abs(raw+shift-int(stamp)) <= 2000,
                'Keyframe exposure timestamp or one-time shift mismatch')
        require(np.allclose(frame['T_world_camera'], pose, rtol=0, atol=1e-10), 'Export changed SI keyframe pose')
        for side in ('left','right'):
            path = exported/side/(frame['key']+'.png')
            require(path.resolve().is_relative_to(exported), 'Image escapes the export')
            image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            require(image is not None and image.shape == (camera['height'],camera['width'],3),
                    'Missing or malformed rectified image: '+str(path))
            images.append((side, frame['key'], path, digest(path)))
    with files['health'].open() as stream:
        health = [r for r in csv.DictReader(stream)
                  if (int(r['map_id']),int(r['init_kf_id'])) == (mid,kid)]
    require(bool(health), 'No tracking health evidence for selected map')
    ok = sum(int(r['state']) == 2 for r in health)
    with files['cloud'].open() as stream:
        header = ''
        for _ in range(100):
            line = stream.readline()
            header += line
            if line.startswith('DATA '):
                break
    points = re.search(r'^POINTS\s+(\d+)\s*$', header, re.MULTILINE)
    require(points is not None and int(points[1]) > 0, 'Sparse cloud has no valid point count')
    return dict(checked, exported=exported, source=source, camera=camera,
                frames=source['frames'], images=images, keyframes=len(stamps), points=int(points[1]),
                tracking_ok_fraction=ok/len(health), hashes={k:digest(p) for k,p in files.items()})


def import_reference(si_run, exported, output, map_id=None, init_kf_id=None):
    checked = inspect_inputs(si_run, exported, map_id, init_kf_id)
    output = Path(output).resolve()
    require(not output.exists(), 'Choose a new output directory')
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.si-import-', dir=output.parent) as td:
        staging = Path(td)/'reference'; dataset=staging/'dataset'; native=staging/'native'
        dataset.mkdir(parents=True); native.mkdir()
        for side in ('left','right'):(dataset/side).mkdir()
        image_records = {}
        for side, key, source, expected in checked['images']:
            target=dataset/side/(key+'.png');shutil.copy2(source,target)
            require(digest(target)==expected, 'Image changed during import')
            image_records[str(target.relative_to(dataset))]=expected
        shutil.copy2(checked['files']['settings'],dataset/'source_calibration.yaml')
        camera=checked['camera'];K=np.asarray(camera['K'])
        # OpenCV reads ORB's dotted scalar keys but its YAML writer rejects
        # them on the OPi's OpenCV version. Write this small scalar file directly.
        settings_lines=['%YAML:1.0', '---', 'File.version: "1.0"', 'Camera.type: "Rectified"']
        for side in ('Camera1','Camera2'):
            for key,value in [('fx',K[0,0]),('fy',K[1,1]),('cx',K[0,2]),('cy',K[1,2])]:
                settings_lines.append(side+'.'+key+': '+repr(float(value)))
        settings_lines += ['Camera.width: '+str(camera['width']), 'Camera.height: '+str(camera['height']),
                           'Stereo.b: '+repr(float(camera['baseline_m']))]
        (dataset/'orbslam3.yaml').write_text('\n'.join(settings_lines)+'\n')
        with (dataset/'stereo.csv').open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=('raw_stamp_ns','stamp_ns','left','right'));writer.writeheader()
            shift=round(camera['camera_timeshift_s']*1e9)
            for frame in checked['frames']:
                key=frame['key'];writer.writerow(dict(raw_stamp_ns=frame['raw_stamp_ns'],
                    stamp_ns=frame['raw_stamp_ns']+shift,left='left/'+key+'.png',right='right/'+key+'.png'))
        manifest=dict(version=1,source_type='orb_slam3_si_frozen_keyframes',bag=checked['source']['bag'],
            bag_report=checked['source']['bag_report'],camera=camera,settings_sha256=checked['hashes']['settings'],
            image_encoding='rectified BGR PNG',stereo_clock='raw camera header + Camera.timeshift once',
            imu_units='gyro rad/s; acceleration m/s^2; original corrected source bag; no IMU reprocessing here',
            imu_exported=False,stereo_pairs=checked['keyframes'],image_sha256=image_records,
            si_source=dict(map_id=checked['map_id'],init_kf_id=checked['init_kf_id'],
                source_map_count=checked['source_map_count'],files_sha256=checked['hashes'],
                export_manifest_sha256=digest(checked['exported']/'manifest.json'),poses_modified=False))
        if 'runtime_identity' in checked['files']:
            runtime = json.loads(checked['files']['runtime_identity'].read_text())
            require(runtime['settings_sha256'] == checked['hashes']['settings'], 'SI runtime calibration changed')
            require(re.fullmatch('[0-9a-f]{64}', runtime['vocabulary_sha256']) is not None,
                    'Invalid SI runtime vocabulary identity')
            manifest['si_source']['vocabulary_sha256'] = runtime['vocabulary_sha256']
        origin = checked['source'].get('recording_first_covered_exposure_shifted_ns')
        if origin is not None:
            require(isinstance(origin, int) and origin <= checked['frames'][0]['trajectory_stamp_ns'],
                    'Invalid recording exposure origin')
            manifest['recording_first_covered_exposure_shifted_ns'] = origin
        write_json(dataset/'export_manifest.json',manifest)
        shutil.copy2(dataset/'export_manifest.json',native/'InputManifest.json')
        for key,name in [('atlas','Map.osa'),('trajectory',checked['stem']+'_KeyFrameTrajectory.txt'),
                         ('camera_trajectory',checked['stem']+'_CameraTrajectory.txt'),
                         ('cloud',checked['stem']+'_sparse.pcd'),('alignment','SI_Alignment.json'),
                         ('health','SI_TrackingHealth.csv')]:shutil.copy2(checked['files'][key],native/name)
        if 'runtime_identity' in checked['files']:
            shutil.copy2(checked['files']['runtime_identity'], native/'SI_RuntimeIdentity.json')
        write_json(native/'NativeMaps.json',dict(source='orb_slam3_si',maps=[dict(map_id=checked['map_id'],
            init_kf_id=checked['init_kf_id'],imu_initialized=True,keyframes=checked['keyframes'],points=checked['points'])],
            selection_note='Only the declared map is used; atlas bytes are preserved, including other maps if present.'))
        write_json(native/'RunStatus.json',dict(frontend='orb_slam3_si',stereo_inertial=True,gaussian_trained=False,
            source_format='SI shutdown exports; normalized by import_si_reference.py',poses_modified=False))
        write_json(native/'Review.json',dict(frontend='orb_slam3_si',tracking_ok_fraction=checked['tracking_ok_fraction'],
            selected_map_id=checked['map_id'],selected_init_kf_id=checked['init_kf_id'],
            scope='Source/export consistency checks; not a physical accuracy or dense quality certification.'))
        write_json(native/'SIImport.json', dict(manifest['si_source'],
            source_world_preserved=True, pose_convention='T_native_map_rectified_left_optical'))
        for name,path in checked['files'].items():require(digest(path)==checked['hashes'][name], 'Source changed during import')
        write_json(staging/'SIImport.json',dict(scene_input='company ROS2 bag and completed SI run',
            source_run=str(checked['run']),source_keyframe_export=str(checked['exported']),
            map_id=checked['map_id'],init_kf_id=checked['init_kf_id'],keyframes=checked['keyframes'],
            atlas_sha256=checked['hashes']['atlas'],trajectory_sha256=checked['hashes']['trajectory'],
            pose_convention='T_native_map_rectified_left_optical',source_world_preserved=True))
        staging.rename(output)
    return dict(output=str(output),dataset=str(output/'dataset'),native_run=str(output/'native'),
                map_id=checked['map_id'],init_kf_id=checked['init_kf_id'],keyframes=checked['keyframes'])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--si-run',type=Path,required=True);p.add_argument('--keyframe-export',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--map-id',type=int);p.add_argument('--init-kf-id',type=int)
    p.add_argument('--check',action='store_true',help='Inspect consistency without creating an import')
    a=p.parse_args()
    if a.check:
        r=inspect_inputs(a.si_run,a.keyframe_export,a.map_id,a.init_kf_id)
        print(json.dumps(dict(passed=True,map_id=r['map_id'],init_kf_id=r['init_kf_id'],keyframes=r['keyframes'])))
    else:print(json.dumps(import_reference(a.si_run,a.keyframe_export,a.output,a.map_id,a.init_kf_id),indent=2))


if __name__=='__main__':
    try:main()
    except (ValueError,OSError,KeyError) as e:sys.exit('SI import failed: '+str(e))
