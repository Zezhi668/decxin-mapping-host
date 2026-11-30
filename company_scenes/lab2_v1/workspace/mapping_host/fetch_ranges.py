#!/usr/bin/env python3
"""Resume a large dependency download using checked HTTP byte-range requests."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import urllib.request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('url')
    parser.add_argument('output', type=Path)
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    partial = args.output.with_name(args.output.name+'.part')
    request = urllib.request.Request(args.url, headers={'Range':'bytes=0-0'})
    with urllib.request.urlopen(request, timeout=60) as response:
        if response.status != 206 or not response.headers.get('Content-Range','').startswith('bytes 0-0/'):
            raise RuntimeError('Server does not honor HTTP ranges')
        size = int(response.headers['Content-Range'].split('/')[-1])
    prefix = partial.stat().st_size if partial.exists() else 0
    if prefix > size:
        raise ValueError('Existing partial download exceeds server size')
    chunk_size = 64*1024*1024
    ranges = [(start, min(start+chunk_size, size)-1) for start in range(prefix, size, chunk_size)]
    def fetch(bounds):
        start, end = bounds
        chunk = partial.with_name(partial.name+f'.range_{start}_{end}')
        expected = end-start+1
        if chunk.exists() and chunk.stat().st_size == expected:
            return chunk
        temporary = chunk.with_suffix(chunk.suffix+'.tmp')
        for attempt in range(5):
            offset = temporary.stat().st_size if temporary.exists() else 0
            if offset == expected:
                break
            if offset > expected:
                raise RuntimeError('Partial range exceeds expected size')
            resume = start+offset
            request = urllib.request.Request(args.url, headers={'Range':f'bytes={resume}-{end}'})
            try:
                with urllib.request.urlopen(request,timeout=120) as response:
                    if response.status != 206 or response.headers.get('Content-Range') != f'bytes {resume}-{end}/{size}':
                        raise RuntimeError('Unexpected range response')
                    with temporary.open('ab') as stream:
                        shutil.copyfileobj(response,stream,1024*1024)
            except (OSError, TimeoutError):
                if attempt == 4:
                    raise
        if temporary.stat().st_size != expected:
            raise RuntimeError('Truncated byte range after retries')
        temporary.replace(chunk)
        print(f'Fetched bytes {start}-{end}',flush=True)
        return chunk
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        chunks = list(pool.map(fetch,ranges))
    # Append only after every missing range is complete. A stopped append leaves
    # a valid contiguous prefix for the next invocation.
    with partial.open('ab') as stream:
        for chunk in chunks:
            with chunk.open('rb') as data:
                shutil.copyfileobj(data,stream,1024*1024)
    if partial.stat().st_size != size:
        raise RuntimeError('Combined size differs from server content length')
    partial.replace(args.output)
    for chunk in chunks:
        chunk.unlink()
    print(f'Completed {args.output}: {size} bytes',flush=True)


if __name__=='__main__':
    main()
