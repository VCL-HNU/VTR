#!/usr/bin/env python3
"""Verify an unused inference bundle without requiring historical results."""
import ast
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--with-weights',action='store_true',help='Also require every original weight file')
    parser.add_argument('--hash-weights',action='store_true',help='Hash all weight bytes (implies --with-weights)')
    args=parser.parse_args()
    errors=[]
    checked=weights=0
    lines=(ROOT/'SHA256SUMS').read_text().splitlines()
    if args.with_weights or args.hash_weights:lines+=(ROOT/'WEIGHTS.sha256').read_text().splitlines()
    for line in lines:
        digest,name=line.split('  ',1)
        path=ROOT/name
        if not path.is_file():
            errors.append('Missing bundle file: '+name)
            continue
        if Path(name).parts[0]=='weights':
            weights+=1
            if path.is_symlink() or path.stat().st_size==0:
                errors.append('Invalid independent model asset: '+name)
            if not args.hash_weights:continue
        actual=hashlib.sha256()
        with path.open('rb') as stream:
            for chunk in iter(lambda:stream.read(1024*1024),b''):actual.update(chunk)
        if actual.hexdigest()!=digest:errors.append('Checksum mismatch: '+name)
        checked+=1
    for path in [ROOT/'run.py',ROOT/'train.py',*(ROOT/'tools').glob('*.py'),*(ROOT/'training').glob('*.py')]:
        ast.parse(path.read_text(),filename=str(path))
    experiments=json.loads((ROOT/'experiments.json').read_text())
    for profile in experiments:
        paths=ROOT/('paths.local.json' if (ROOT/'paths.local.json').is_file() else 'paths.example.json')
        proc=subprocess.run([sys.executable,str(ROOT/'run.py'),profile['id'],'--paths',str(paths),'--gpu','4','--dry-run'],capture_output=True,text=True)
        if proc.returncode:errors.append('Dry-run failed: '+profile['id']+' '+proc.stderr)
    for name in ['libero_dp','libero_pi0','libero_fastwam']:
        lib=ROOT/'code'/name/'libero/libero'
        if len(list((lib/'init_files').rglob('*.pruned_init')))<40:
            errors.append('Missing LIBERO initial states: '+name)
        assets=lib/'assets'
        if assets.exists() and not assets.resolve().samefile(ROOT/'assets/libero_assets'):
            errors.append('Incorrect simulator asset link: '+name)
        elif not assets.exists() and not (ROOT/'assets/libero_assets').is_dir():
            errors.append('Missing simulator assets: '+name)
    paths=json.loads((ROOT/('paths.local.json' if (ROOT/'paths.local.json').is_file() else 'paths.example.json')).read_text())
    for key in ['pi0_base','pi0_tokenizer','pi0_libero_checkpoint','pi0_metaworld_checkpoint',
                'dp_libero_checkpoint','dp_metaworld_checkpoint','fastwam_checkpoint']:
        path=Path(paths[key])
        if not path.is_absolute():path=ROOT/path
        if (args.with_weights or args.hash_weights) and not path.exists():errors.append('Missing model asset: '+str(path))
    print(json.dumps({'files_hashed':checked,'model_files_checked':weights,'profiles':len(experiments),
                      'errors':errors,'full_model_hashes_checked':args.hash_weights,'gpu_inference_started':False},indent=2))
    if errors:raise SystemExit(1)


if __name__=='__main__':main()
