#!/usr/bin/env python3
"""Open an orbslam3_decxin saved atlas or an XYZ/RGB PCD point cloud."""
import argparse
import ctypes.util
import os
from pathlib import Path
import shlex
import subprocess
import sys

WORKSPACE = Path(__file__).resolve().parents[1]


def build_viewer(root):
    source = WORKSPACE / 'tools/decxin_atlas_viewer.cpp'
    binary = WORKSPACE / 'build_decxin_atlas_viewer/decxin_atlas_viewer'
    library = root / 'lib/libORB_SLAM3.so'
    if not library.is_file():
        raise RuntimeError(f'ORB-SLAM3 library not found: {library}')
    if binary.is_file() and binary.stat().st_mtime > max(source.stat().st_mtime, library.stat().st_mtime):
        return binary
    binary.parent.mkdir(parents=True, exist_ok=True)
    includes = [root, root/'include', root/'include/CameraModels',
                root/'Thirdparty/Sophus', Path('/usr/include/eigen3')]
    libraries = [root/'lib', root/'Thirdparty/DBoW2/lib', root/'Thirdparty/g2o/lib',
                 Path('/usr/local/lib')]
    opencv = shlex.split(subprocess.check_output(['pkg-config', '--cflags', '--libs', 'opencv4'], text=True))
    pcl_header = next(Path('/usr/include').glob('pcl-*/pcl/io/pcd_io.h'), None)
    if not pcl_header or not ctypes.util.find_library('pcl_io'):
        raise RuntimeError('PCD support needs the installed PCL development headers and pcl_io library')
    includes.append(pcl_header.parents[2])
    command = ['c++', '-std=c++17', '-O2', '-Wno-deprecated-declarations']
    command += [f'-I{p}' for p in includes]
    command += [str(source)] + [f'-L{p}' for p in libraries]
    temporary = binary.with_name(binary.name + f'.{os.getpid()}.tmp')
    command += ['-Wl,-rpath,' + ':'.join(map(str, libraries)), '-lORB_SLAM3', '-lDBoW2',
                '-lg2o', '-lpangolin', '-lGL', '-lGLEW', '-lboost_serialization', '-lcrypto',
                '-lpcl_io', '-lpcl_common',
                *opencv, '-lpthread', '-o', str(temporary)]
    print('Building saved-map viewer (first use or updated source)...', flush=True)
    try:
        subprocess.run(command, check=True)
        temporary.replace(binary)
    finally:
        temporary.unlink(missing_ok=True)
    return binary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('map', type=Path, help='Result directory, .osa atlas or .pcd point cloud')
    parser.add_argument('--inspect', action='store_true', help='Validate atlas and list its maps without opening a window')
    parser.add_argument('--map-id', type=int, help='Select a retained map by ID; default: largest map')
    parser.add_argument('--vocabulary', type=Path, help='Vocabulary used when saving the atlas')
    parser.add_argument('--screenshot', type=Path, help='Save the initial viewer window to this PNG file')
    parser.add_argument('--auto-close-seconds', type=float, default=0, help='Close the viewer after this many seconds (0: keep open)')
    args = parser.parse_args()
    atlas = args.map.expanduser().resolve()
    if atlas.is_dir():
        atlas /= 'Map.osa'
    if not atlas.is_file():
        parser.error(f'Saved atlas not found: {atlas}')
    pcd = atlas.suffix.lower() == '.pcd'
    if pcd and args.map_id is not None:
        parser.error('--map-id applies to an atlas; a PCD contains one point cloud')
    if args.auto_close_seconds < 0:
        parser.error('--auto-close-seconds must be nonnegative')
    if args.screenshot and (args.inspect or args.screenshot.suffix.lower() != '.png'):
        parser.error('--screenshot requires a .png path and a graphical viewer')
    if not args.inspect and not (os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY')):
        parser.error('No desktop display found. Run this from a terminal on the monitor, or use --inspect.')
    root = Path(os.environ.get('ORB_SLAM3_ROOT', '/home/gkk/ORB_SLAM3')).expanduser().resolve()
    vocabulary = (args.vocabulary or root/'Vocabulary/ORBvoc.txt').expanduser().resolve()
    if not pcd and not vocabulary.is_file():
        parser.error(f'Vocabulary not found: {vocabulary}')
    binary = build_viewer(root)
    screenshot = args.screenshot.expanduser().resolve() if args.screenshot else None
    if screenshot:
        if screenshot.exists():
            parser.error(f'Screenshot already exists: {screenshot}')
        screenshot.parent.mkdir(parents=True, exist_ok=True)
    command = [str(binary), str(atlas), str(vocabulary),
               str(args.map_id if args.map_id is not None else -1),
               '1' if args.inspect else '0', str(args.auto_close_seconds),
               str(screenshot.with_suffix('')) if screenshot else '', '']
    print(f'Opening saved map: {atlas}\nThe input file is opened read-only; no bag replay is needed.', flush=True)
    return subprocess.call(command)


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (RuntimeError, subprocess.CalledProcessError) as error:
        print(f'Error: {error}', file=sys.stderr)
        sys.exit(1)
