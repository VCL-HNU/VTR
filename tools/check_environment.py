#!/usr/bin/env python3
"""Import-only checks; never load policy weights, allocate CUDA memory or run episodes."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--family',choices=['dp','pi0','fastwam'])
    args=parser.parse_args()
    if args.family:
        import torch
        import numpy as np
        import libero
        from libero.libero import benchmark, get_libero_path
        if args.family=='dp':
            from diffusion_policy.policy.diffusion_unet_image_policy import DiffusionUnetImagePolicy
            from diffusion_policy.policy.masked_diffusion_unet_image_policy import MaskedDiffusionUnetImagePolicy
            from diffusion_policy.model.vision.multi_image_obs_encoder import MultiImageObsEncoder
        elif args.family=='pi0':
            from lerobot.policies.pi0 import PI0Policy
            from transformers import GemmaTokenizer
            import metaworld
        else:
            import run_eval_local
            from lerobot.policies.fastwam.modeling_fastwam import FastWAMPolicy
        suites=benchmark.get_benchmark_dict()
        assert all(suites[s]().n_tasks==10 for s in ['libero_spatial','libero_object','libero_goal','libero_10'])
        assert Path(get_libero_path('assets')).samefile(ROOT/'assets/libero_assets')
        assert np.allclose(torch.ones(3).numpy(),np.ones(3))
        print(json.dumps({'family':args.family,'python':sys.version,'torch':torch.__version__,
                          'numpy':np.__version__,'libero':libero.__file__,'imports':'passed',
                          'gpu_weights_loaded':False},ensure_ascii=False))
        return
    paths=json.loads((ROOT/'paths.local.json').read_text())
    report={}
    for family in ['dp','pi0','fastwam']:
        env=os.environ.copy()
        env.update(CUDA_VISIBLE_DEVICES='',HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',
                   OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',
                   MUJOCO_GL='glx',PYOPENGL_PLATFORM='glx')
        env['PYTHONDONTWRITEBYTECODE']='1'
        entries={'dp':['code/DP/diffusion_policy','code/libero_dp'],
                 'pi0':['code/Π0/lerobot/src','code/Π0/transformers-openpi/src','code/libero_pi0'],
                 'fastwam':['code/fastwam/lerobot/src','code/fastwam/upstream/src','code/fastwam/inference','code/libero_fastwam']}[family]
        env['PYTHONPATH']=':'.join(str(ROOT/e) for e in entries)
        env['LIBERO_CONFIG_PATH']=str(ROOT/'runtime'/('libero_'+('dp' if family=='dp' else family)))
        command=[paths[family+'_python'],str(Path(__file__).resolve()),'--family',family]
        proc=subprocess.run(command,env=env,capture_output=True,text=True)
        log=ROOT/'runtime/checks'/f'check_environment_{family}.log'
        log.parent.mkdir(parents=True,exist_ok=True)
        log.write_text(proc.stdout+proc.stderr)
        report[family]={'passed':proc.returncode==0,'log':str(log.relative_to(ROOT))}
        print(f'{family}: '+('PASS' if proc.returncode==0 else 'FAIL'))
    (ROOT/'runtime/checks/environment_validation.json').write_text(json.dumps(report,indent=2)+'\n')
    if not all(x['passed'] for x in report.values()):raise SystemExit(1)


if __name__=='__main__':main()
