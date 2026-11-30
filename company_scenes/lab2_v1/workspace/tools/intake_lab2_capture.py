#!/usr/bin/env python3
"""Preserve and validate the received lab2 capture without changing its SSD copy."""
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from decxin_bag_metadata import finalize_bag, read_metadata
from verify_decxin_bags import verify

SOURCE = Path('/media/gkk/Extreme SSD/GY_map/warehouse_captrue_08S')
TARGET = ROOT / 'datasets_decxin/lab2_capture_08s'
EVIDENCE = ROOT / 'output/company_reconstruction/lab2_intake'


def save(name, value):
    path = EVIDENCE / name
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def main():
    if TARGET.exists() or EVIDENCE.exists():
        raise ValueError('Intake output already exists; preserve it and investigate before rerunning')
    files = sorted(SOURCE.glob('*.db3'))
    if not files or any(p.stat().st_size for p in SOURCE.glob('*-wal')):
        raise ValueError('Expected closed SQLite splits with no outstanding WAL')
    if shutil.disk_usage(ROOT).free < sum(p.stat().st_size for p in files) + 10 * 1024**3:
        raise ValueError('Need room for the capture plus 10 GiB working space')
    EVIDENCE.mkdir(parents=True)
    TARGET.mkdir()
    (TARGET / '.recording_incomplete').write_text('Validated intake copy is being prepared.\n')
    received = EVIDENCE / 'received_metadata'
    received.mkdir()
    for name in ('metadata.yaml', 'metadata.checkpoint.yaml', '.recording_incomplete'):
        if (SOURCE / name).is_file():
            shutil.copy2(SOURCE / name, received / name)
    state = dict(scene='lab2', source=str(SOURCE), bag=str(TARGET),
                 source_modified=False, calibration_status='missing; physical rig confirmation required',
                 started_epoch=time.time(), files=[], status='copying')
    save('Intake.json', state)
    for path in files:
        before = path.stat()
        checksum = hashlib.sha256()
        with path.open('rb') as source, (TARGET / path.name).open('xb') as output:
            for chunk in iter(lambda: source.read(8 * 1024**2), b''):
                checksum.update(chunk)
                output.write(chunk)
        after = path.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError('Source changed during transfer: ' + path.name)
        copied = hashlib.sha256()
        with (TARGET / path.name).open('rb') as output:
            for chunk in iter(lambda: output.read(8 * 1024**2), b''):
                copied.update(chunk)
        if copied.hexdigest() != checksum.hexdigest():
            raise ValueError('Copy checksum mismatch: ' + path.name)
        con = sqlite3.connect((TARGET / path.name).as_uri() + '?mode=ro&immutable=1', uri=True)
        try:
            integrity = con.execute('pragma integrity_check').fetchall()
        finally:
            con.close()
        if integrity != [('ok',)]:
            raise ValueError('SQLite integrity failed: ' + path.name)
        state['files'].append(dict(name=path.name, bytes=before.st_size,
            sha256=checksum.hexdigest(), source_mtime_ns=before.st_mtime_ns,
            destination_sha256_verified=True, integrity_check='ok'))
        save('Intake.json', state)
        print('Verified copy:', path.name, flush=True)
    # Only rebuild the local derivative, retaining received metadata as evidence.
    info = finalize_bag(TARGET)
    read_metadata(TARGET)
    state.update(status='validating_payloads', metadata_message_count=info['message_count'])
    save('Intake.json', state)
    validation = verify(TARGET)
    save('BagVerification.json', validation)
    if validation['status'] != 'PASS':
        (TARGET / '.recording_incomplete').write_text('Payload validation failed; inspect BagVerification.json.\n')
        raise ValueError('Payload verification failed')
    state.update(status='bag_validated_calibration_pending', finished_epoch=time.time())
    save('Intake.json', state)
    print(json.dumps(state, indent=2), flush=True)


if __name__ == '__main__':
    main()
