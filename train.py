#!/usr/bin/env python3
"""Launch an isolated Linux training process with the bundled policy sources."""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
PROFILES = ('dp_libero', 'dp_metaworld', 'pi0_libero', 'pi0_metaworld', 'fastwam_libero')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('profile', choices=PROFILES)
    p.add_argument('--dataset-root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--paths', type=Path, default=ROOT/'paths.local.json')
    p.add_argument('--gpu', type=int, default=0)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--dry-run', action='store_true')
    args, extra = p.parse_known_args()
    family = args.profile.split('_')[0]
    paths = json.loads(args.paths.read_text(encoding='utf-8'))
    script = 'training.train_dp' if family == 'dp' else 'training.train_lerobot'
    command = [paths[family+'_python'], '-u', '-m', script,
               '--config', str(ROOT/'configs/training'/f'{args.profile}.json'),
               '--dataset-root', str(args.dataset_root.resolve()), '--output', str(args.output.resolve()), *extra]
    if family != 'dp':
        command += ['--family', family]
    print(shlex.join(command), flush=True)
    if args.dry_run:
        return
    if sys.platform != 'linux':
        p.error('Training launcher targets Linux x86_64 NVIDIA servers')
    if not Path(command[0]).is_file():
        p.error('Configure '+family+'_python in paths.local.json first')
    env = os.environ.copy()
    entries = {'dp': ['code/DP/diffusion_policy'],
               'pi0': ['code/Π0/lerobot/src', 'code/Π0/transformers-openpi/src'],
               'fastwam': ['code/fastwam/lerobot/src', 'code/fastwam/upstream/src', 'code/fastwam/inference']}[family]
    env['PYTHONPATH'] = os.pathsep.join([str(ROOT), *(str(ROOT/e) for e in entries)])
    env.update(CUDA_VISIBLE_DEVICES=str(args.gpu), TOKENIZERS_PARALLELISM='false',
               OMP_NUM_THREADS=str(args.threads), MKL_NUM_THREADS=str(args.threads),
               OPENBLAS_NUM_THREADS='1', PYTHONUTF8='1')
    raise SystemExit(subprocess.call(command, cwd=ROOT, env=env))


if __name__ == '__main__':
    main()
