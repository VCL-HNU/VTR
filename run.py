#!/usr/bin/env python3
"""One portable entry point for the extracted experiment profiles."""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parent


def wait_with_reports(process,refresh,timing):
    while True:
        try:return process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            if not timing:refresh()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('experiment',nargs='?')
    parser.add_argument('--list',action='store_true')
    parser.add_argument('--gpu',type=int,default=0,help='Physical NVIDIA GPU index')
    parser.add_argument('--output',type=Path,help='Fresh directory; defaults to outputs/<profile>/<timestamp>')
    parser.add_argument('--paths',type=Path,default=ROOT/'paths.local.json')
    parser.add_argument('--cpus',help='Optional taskset CPU list, e.g. 24-27')
    parser.add_argument('--threads',type=int,help='Defaults to 1 for selected ablations, 4 otherwise')
    parser.add_argument('--smoke',action='store_true',help='One task, one episode; not a paper result')
    parser.add_argument('--dry-run',action='store_true',help='Print commands; do not stage assets or run GPU work')
    args=parser.parse_args()
    experiments=json.loads((ROOT/'experiments.json').read_text())
    byid={p['id']:p for p in experiments}
    ablations=json.loads((ROOT/'ablation_config.json').read_text())
    aliases=ablations['aliases']
    if args.list:
        for alias,target in aliases.items():print(alias+'\tselected ablation\t'+target)
        for p in experiments:print(p['id']+'\t'+p['status']+'\t'+p['note'])
        return
    requested=args.experiment
    args.experiment=aliases.get(requested,requested)
    if args.experiment not in byid:parser.error('Choose a profile from --list')
    p=byid[args.experiment]
    timing=p.get('kind')=='matched_timing'
    if args.threads is None:args.threads=1 if timing or p['id'] in aliases.values() else 4
    if args.threads<1:parser.error('--threads must be positive')
    if timing and args.threads!=1:parser.error('Matched timing requires --threads 1 on an idle RTX A6000')
    if not args.paths.is_file():
        parser.error('Missing paths configuration: copy paths.example.json to paths.local.json and set local Python paths first')
    paths=json.loads(args.paths.read_text())
    python=paths[p['family']+'_python']
    output=(args.output or ROOT/'outputs'/p['id']/time.strftime('%Y%m%d_%H%M%S')).resolve()
    groups=['easy','medium','hard','very_hard'] if p['id']=='pi0_metaworld_vtr' and not args.smoke else [None]
    commands=[]
    for group in groups:
        target=output/group if group else output
        command=[python,'-u',str(ROOT/'tools/worker.py'),p['id'],'--output',str(target),'--gpu',str(args.gpu)]
        if args.smoke:command+=['--smoke']
        if p['family']!='fastwam' and not timing:command=['xvfb-run','-a','-s','-screen 0 1280x1024x24',*command]
        if args.cpus:command=['taskset','-c',args.cpus,*command]
        commands.append((group,target,command))
        print((f'VTR_COPY_META_GROUP={group} ' if group else '')+shlex.join(command),flush=True)
    print('Profile:',p['id'],flush=True)
    if p['note']:print(p['note'],flush=True)
    if args.dry_run:return
    if sys.platform!='linux':parser.error('Run on a Linux x86_64 NVIDIA server; see ENVIRONMENT.md')
    if not Path(python).is_file():parser.error('Python interpreter does not exist: '+python+'; update paths.local.json')
    if output.exists() and any(output.iterdir()):parser.error('Output is not empty; use a fresh directory.')
    output.mkdir(parents=True,exist_ok=True)
    sys.path.insert(0,str(ROOT/'tools'))
    from prepare_assets import prepare
    required={'dp':['dp_'+p['benchmark']+'_checkpoint'],
              'pi0':['pi0_'+p['benchmark']+'_checkpoint','pi0_tokenizer'],
              'fastwam':['fastwam_checkpoint']}[p['family']]
    if p['id'].startswith('pi0_metaworld'):required+=['pi0_base']
    prepare(args.paths,required_models=required)
    env=os.environ.copy()
    temporary=ROOT/'runtime/tmp'
    cache=ROOT/'runtime/cache'
    temporary.mkdir(parents=True,exist_ok=True)
    cache.mkdir(parents=True,exist_ok=True)
    env.setdefault('TMPDIR',str(temporary))
    env.setdefault('TMP',env['TMPDIR'])
    env.setdefault('TEMP',env['TMPDIR'])
    env.setdefault('XDG_CACHE_HOME',str(cache))
    # Select and bound one process; do not change any running evaluation.
    env.update(CUDA_VISIBLE_DEVICES=str(args.gpu),CUDA_DEVICE_ORDER='PCI_BUS_ID',
               OMP_NUM_THREADS=str(args.threads),MKL_NUM_THREADS=str(args.threads),
               OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS=str(args.threads),
               TOKENIZERS_PARALLELISM='false',HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',
               PYTHONUNBUFFERED='1',VTR_COPY_THREADS=str(args.threads))
    env['PYTHONDONTWRITEBYTECODE']='1'
    env.update(OMP_THREAD_LIMIT=str(args.threads),LP_NUM_THREADS=str(args.threads),
               OPENCV_FOR_THREADS_NUM=str(args.threads),MESA_GLTHREAD='false')
    env.pop('PYTHONPATH',None)
    for key in list(env):
        if key.startswith(('PI0_MT_STATE2_','PI0_RESIDENT_','PI0_MODEL_LOAD_','FASTWAM_STATE2_')):env.pop(key)
    backend='egl' if timing or p['family']=='fastwam' else ('glfw' if p['benchmark']=='metaworld' else 'glx')
    env.update(MUJOCO_GL=backend,PYOPENGL_PLATFORM='egl' if backend=='egl' else 'glx')
    if p['family']=='dp':
        env['PYTHONPATH']=str(ROOT/'code/DP/diffusion_policy')+':'+str(ROOT/'code/libero_dp')
        lib='libero_dp'
    elif p['family']=='fastwam':
        env['PYTHONPATH']=':'.join(str(ROOT/x) for x in ['code/fastwam/lerobot/src','code/fastwam/upstream/src','code/fastwam/inference','code/libero_fastwam'])
        lib='libero_fastwam'
    else:
        env['PYTHONPATH']=':'.join(str(ROOT/x) for x in ['code/Π0/lerobot/src','code/Π0/transformers-openpi/src','code/Π0','code/libero_pi0'])
        lib='libero_pi0'
    env['LIBERO_CONFIG_PATH']=str(ROOT/'runtime'/lib)
    manifest=dict(profile=p,requested_experiment=requested,physical_gpu=args.gpu,threads=args.threads,cpus=args.cpus,
                  smoke=args.smoke,paths_file=str(args.paths.resolve()),commands=[c for _,_,c in commands],
                  note='No training or checkpoint downloads performed by this launcher.')
    (output/'reproduction_manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n')
    from report_results import collect_results,format_results,save_report
    with (output/'launcher.log').open('a',buffering=1) as log:
        last_report=None
        def publish(phase,strict=False):
            nonlocal last_report
            report=collect_results(output,p,args.smoke,phase,strict)
            save_report(output,report)
            rendered=format_results(report)
            if rendered!=last_report:
                print(rendered,flush=True)
                log.write(rendered)
                last_report=rendered
            return report
        def refresh():
            try:publish('running')
            except (OSError,ValueError,KeyError) as error:
                log.write('[result reporting pending] '+str(error)+'\n')
        if not timing:refresh()
        for index,(group,target,command) in enumerate(commands):
            target.mkdir(parents=True,exist_ok=True)
            if group:env['VTR_COPY_META_GROUP']=group
            process=subprocess.Popen(command,env=env,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
            try:returncode=wait_with_reports(process,refresh,timing)
            except BaseException:
                publish('failed')
                raise
            phase='failed' if returncode else 'complete' if index==len(commands)-1 else 'running'
            try:report=publish(phase,strict=returncode==0)
            except (OSError,ValueError,KeyError,TypeError) as error:
                save_report(output,{'experiment':p['id'],'benchmark':p['benchmark'],'status':'failed',
                                    'run_status':phase,'reporting_error':str(error)})
                log.write('[result reporting failed] '+str(error)+'\n')
                raise SystemExit('Result accounting failed; raw records are preserved: '+str(error))
            if returncode:raise SystemExit(f'Inference exited {returncode}; see {output / "launcher.log"}')
            if phase=='complete' and report['status']!='complete':
                raise SystemExit('Inference returned without all requested episode results; see aggregate_summary.json')
    print('Finished:',output)


if __name__=='__main__':main()
