#!/usr/bin/env python3
"""Resume checked byte ranges, then verify the released FoundationStereo model."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import time
import urllib.request

from prepare_dataset import sha256

URL = 'https://huggingface.co/pablovela5620/foundation-stereo/resolve/main/'
SHA256 = '60e79bde9c6a00acea551625ff814fe06e5a6806e2c0c9829baee248de87c5f1'
SIZE = 3298527334


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output', type=Path)
    p.add_argument('--workers', type=int, default=16)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    target = args.output/'model_best_bp2.pth'
    if target.exists():
        if sha256(target) != SHA256:
            raise ValueError('Existing checkpoint checksum mismatch')
        if not (args.output/'cfg.yaml').exists():
            with urllib.request.urlopen(URL+'cfg.yaml', timeout=30) as response:
                (args.output/'cfg.yaml').write_bytes(response.read())
        return
    chunk_size = 32*1024*1024

    def fetch(start):
        end = min(start+chunk_size, SIZE)-1
        part = args.output/f'checkpoint.part_{start}_{end}'
        temporary = part.with_name(part.name+'.tmp')
        if part.exists() and part.stat().st_size == end-start+1:
            return part
        while not temporary.exists() or temporary.stat().st_size < end-start+1:
            # Resume partial bodies too: the network can close an otherwise
            # correctly signed range before delivering every requested byte.
            cursor = start+(temporary.stat().st_size if temporary.exists() else 0)
            piece_end = min(cursor+8*1024*1024-1, end)
            for attempt in range(12):
                try:
                    req = urllib.request.Request(URL+'model_best_bp2.pth?download=true&range='+str(cursor)+'_'+str(piece_end)+'_'+str(attempt),
                                                 headers={'Range': f'bytes={cursor}-{piece_end}'})
                    with urllib.request.urlopen(req, timeout=60) as response:
                        if response.status != 206 or response.headers.get('Content-Range') != f'bytes {cursor}-{piece_end}/{SIZE}':
                            raise ValueError('Server returned an unexpected byte range')
                        with temporary.open('ab') as out:
                            shutil.copyfileobj(response, out, 1024*1024)
                    if temporary.stat().st_size <= cursor-start:
                        raise ValueError('Range made no progress')
                    break
                except Exception as exc:
                    if temporary.exists() and temporary.stat().st_size > cursor-start:
                        break
                    if attempt == 11:
                        raise
                    print(f'Retrying byte {cursor}: {type(exc).__name__}', flush=True)
                    time.sleep(min(10, 2+attempt))
        if temporary.stat().st_size != end-start+1:
            raise ValueError('Incorrect assembled chunk size')
        temporary.replace(part)
        print(f'Downloaded {end+1}/{SIZE}', flush=True)
        return part
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        parts = list(pool.map(fetch, range(0, SIZE, chunk_size)))
    partial = target.with_suffix('.tmp')
    with partial.open('wb') as out:
        for part in parts:
            with part.open('rb') as source:
                shutil.copyfileobj(source, out, 1024*1024)
    if sha256(partial) != SHA256:
        raise ValueError('Assembled checkpoint checksum mismatch')
    partial.replace(target)
    for part in parts:
        part.unlink()
    with urllib.request.urlopen(URL+'cfg.yaml', timeout=30) as response:
        (args.output/'cfg.yaml').write_bytes(response.read())
    print('Verified FoundationStereo checkpoint '+SHA256, flush=True)


if __name__ == '__main__':
    main()
