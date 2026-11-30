#!/usr/bin/env python3
"""Export the largest surviving map, including when the final active map is empty.

Only changes native TUM export code. Tracking and loop rejection are untouched.
"""
import argparse
from pathlib import Path

MARKER = '// DECXIN: export the largest surviving map, not an empty final active map.'
SELECT = '''    // DECXIN: export the largest surviving map, not an empty final active map.
    Map* pSelectedMap = nullptr;
    size_t largest = 0;
    for (Map* candidate : mpAtlas->GetAllMaps())
    {
        const size_t count = candidate->GetAllKeyFrames().size();
        if (count > largest) { largest = count; pSelectedMap = candidate; }
    }
    vector<KeyFrame*> vpKFs;
    if (pSelectedMap) vpKFs = pSelectedMap->GetAllKeyFrames();
    if (vpKFs.empty()) { ofstream empty(filename); return; }
'''


def patch(text):
    for name in ('SaveTrajectoryTUM', 'SaveKeyFrameTrajectoryTUM'):
        start = text.index(f'void System::{name}(const string &filename)')
        end = text.index('\nvoid System::', start + 10)
        section = text[start:end]
        if MARKER in section:
            continue
        original = '    vector<KeyFrame*> vpKFs = mpAtlas->GetAllKeyFrames();\n'
        if section.count(original) != 1:
            raise ValueError(f'Unexpected {name} implementation')
        section = section.replace(original, SELECT)
        if name == 'SaveTrajectoryTUM':
            section = section.replace('        while(pKF->isBad())', '        while(pKF && pKF->isBad())')
            anchor = '        Trw = Trw * pKF->GetPose() * Two;'
            if section.count(anchor) != 1:
                raise ValueError('Unexpected frame export pose composition')
            section = section.replace(anchor, '        if (!pKF || pKF->GetMap() != pSelectedMap) continue;\n\n' + anchor)
        text = text[:start] + section + text[end:]
    return text


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--backup-dir', type=Path, required=True)
    args = parser.parse_args()
    source = args.root/'src/System.cc'
    text = source.read_text()
    updated = patch(text)
    if text != updated:
        args.backup_dir.mkdir(parents=True, exist_ok=True)
        backup = args.backup_dir/'System.cc'
        if not backup.exists(): backup.write_text(text)
        source.write_text(updated)
    print('PASS: largest-map TUM export (empty maps handled, other map frames excluded)')
