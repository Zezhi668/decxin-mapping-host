#!/usr/bin/env python3
"""Apply the minimal numerical fix to the isolated pinned DN-Splatter source."""
import argparse
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkout', type=Path)
    args = p.parse_args()
    source = args.checkout/'dn_splatter/dn_model.py'
    original = 'normals_im = normals_im / normals_im.norm(dim=-1, keepdim=True)'
    fixed = original+'.clamp_min(1e-6)'
    text = source.read_text()
    if fixed in text:
        return
    if text.count(original) != 1:
        raise ValueError('Unexpected upstream source; review before applying numerical fix')
    source.write_text(text.replace(original, fixed))


if __name__ == '__main__':
    main()
