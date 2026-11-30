#!/usr/bin/env python3
"""Regenerate source checksums from Git's staged bytes, excluding models and local data."""
import hashlib
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def main():
    records = subprocess.check_output(['git', 'ls-files', '--stage', '-z'], cwd=ROOT).split(b'\0')
    files = []
    for record in records:
        if not record:
            continue
        metadata, name = record.split(b'\t', 1)
        mode, sha, stage = metadata.split()
        path = name.decode('utf-8')
        if stage != b'0':
            raise RuntimeError('Resolve merge conflicts before updating checksums')
        if mode == b'120000' or path == 'SHA256SUMS':
            continue
        if path.startswith(('weights/', 'datasets/', 'data/', 'runtime/', 'outputs/')) or path == 'paths.local.json':
            raise RuntimeError('Local-only asset was staged: '+path)
        files.append((path, sha))
    process = subprocess.Popen(['git', 'cat-file', '--batch'], cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    lines = []
    for path, sha in sorted(files):
        process.stdin.write(sha+b'\n')
        process.stdin.flush()
        header = process.stdout.readline().split()
        if len(header) != 3 or header[1] != b'blob':
            raise RuntimeError('Unexpected Git object for '+path)
        size = int(header[2])
        content = process.stdout.read(size)
        if len(content) != size or process.stdout.read(1) != b'\n':
            raise RuntimeError('Incomplete Git object: '+path)
        lines.append(hashlib.sha256(content).hexdigest()+'  '+path)
    process.stdin.close()
    if process.wait():
        raise RuntimeError('git cat-file failed')
    (ROOT/'SHA256SUMS').write_bytes(('\n'.join(lines)+'\n').encode('utf-8'))
    print('Updated staged source checksums:', len(lines))


if __name__ == '__main__':
    main()
