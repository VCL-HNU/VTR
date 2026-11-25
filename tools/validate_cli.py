#!/usr/bin/env python3
"""Validate every runnable profile's real arguments/config decoding, without inference."""
from concurrent.futures import ThreadPoolExecutor
import argparse
import json
import os
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('profiles',nargs='*',help='Optional profile IDs; default: all runnable profiles')
    args=parser.parse_args()
    paths=json.loads((ROOT/'paths.local.json').read_text())
    profiles=json.loads((ROOT/'experiments.json').read_text())
    if set(args.profiles)-{p['id'] for p in profiles}:parser.error('Unknown profile ID')
    def one(profile):
        family=profile['family'];id=profile['id']
        env=os.environ.copy()
        env.update(CUDA_VISIBLE_DEVICES='',HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',
                   OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
                   MUJOCO_GL='glx',PYOPENGL_PLATFORM='glx',VTR_COPY_CHECK_ARGS='1',VTR_COPY_THREADS='1')
        env['PYTHONDONTWRITEBYTECODE']='1'
        entries={'dp':['code/DP/diffusion_policy','code/libero_dp'],
                 'pi0':['code/Π0/lerobot/src','code/Π0/transformers-openpi/src','code/Π0','code/libero_pi0'],
                 'fastwam':['code/fastwam/lerobot/src','code/fastwam/upstream/src','code/fastwam/inference','code/libero_fastwam']}[family]
        env['PYTHONPATH']=':'.join(str(ROOT/e) for e in entries)
        env['LIBERO_CONFIG_PATH']=str(ROOT/'runtime'/('libero_'+family))
        out=ROOT/'runtime/checks/validation_runs'/id
        out.mkdir(parents=True,exist_ok=True)
        command=[paths[family+'_python'],str(ROOT/'tools/worker.py'),id,'--gpu','4','--output',str(out),'--smoke']
        proc=subprocess.run(command,env=env,capture_output=True,text=True)
        file=ROOT/'runtime/checks/cli'/f'{id}.log';file.parent.mkdir(parents=True,exist_ok=True)
        file.write_text(proc.stdout+proc.stderr)
        print(id+': '+('PASS' if proc.returncode==0 else 'FAIL'),flush=True)
        return id,{'passed':proc.returncode==0,'log':str(file.relative_to(ROOT))}
    selected=[p for p in profiles if p['status']!='unverified' and (not args.profiles or p['id'] in args.profiles)]
    with ThreadPoolExecutor(max_workers=2) as pool:report=dict(pool.map(one,selected))
    file=ROOT/'runtime/checks/cli_validation.json'
    previous=json.loads(file.read_text()) if args.profiles and file.exists() else {}
    previous.update(report)
    file.write_text(json.dumps(previous,indent=2)+'\n')
    if not all(x['passed'] for x in report.values()):raise SystemExit(1)


if __name__=='__main__':main()
