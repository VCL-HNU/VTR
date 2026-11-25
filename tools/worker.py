#!/usr/bin/env python3
"""Path adapter around unchanged archived evaluators, selected in an isolated process."""
import argparse
from contextlib import contextmanager, nullcontext
import importlib.util
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
CODE=ROOT/'code'
SUITES=['libero_spatial','libero_object','libero_goal','libero_10']


def load(file,name='archived_evaluator'):
    file=Path(file)
    sys.path.insert(0,str(file.parent))
    spec=importlib.util.spec_from_file_location(name,file)
    module=importlib.util.module_from_spec(spec)
    sys.modules[name]=module
    spec.loader.exec_module(module)
    return module


def call(module,args,function='main'):
    sys.argv=[module.__file__,*map(str,args)]
    if os.environ.get('VTR_COPY_CHECK_ARGS')=='1':
        fn=getattr(module,function)
        # lerobot_eval.main is a logging wrapper around the decorated eval_main.
        # Decode only that config; never enter its environment/model factory.
        if hasattr(module,'eval_main') and hasattr(module.eval_main,'__wrapped__'):
            fn=module.eval_main
        if hasattr(fn,'__wrapped__'):
            from lerobot.configs import parser
            from lerobot.configs.eval import EvalPipelineConfig
            def parsed(cfg: EvalPipelineConfig):
                print('CONFIG PARSED:',cfg.policy.type,cfg.policy.n_action_steps,cfg.env.type,cfg.env.task)
            return parser.wrap()(parsed)()
        if hasattr(module,'parse_args'):
            parsed=module.parse_args()
            print('ARGUMENTS PARSED:',vars(parsed))
            return
        class Parsed(Exception):pass
        original=argparse.ArgumentParser.parse_args
        def stop_after_parse(parser,*a,**kw):
            value=original(parser,*a,**kw)
            print('ARGUMENTS PARSED:',vars(value))
            raise Parsed
        argparse.ArgumentParser.parse_args=stop_after_parse
        try:fn()
        except Parsed:pass
        finally:argparse.ArgumentParser.parse_args=original
        return
    return getattr(module,function)()


@contextmanager
def cache_pi0():
    """Keep one model resident across all tasks of a selected experiment."""
    from lerobot.policies.pi0 import PI0Policy
    original=PI0Policy.from_pretrained
    descriptor=PI0Policy.__dict__.get('from_pretrained')
    held=[]
    def get(*args,**kwargs):
        if not held:held.append(original(*args,**kwargs))
        return held[0]
    PI0Policy.from_pretrained=staticmethod(get)
    try:yield
    finally:
        if descriptor is None:delattr(PI0Policy,'from_pretrained')
        else:setattr(PI0Policy,'from_pretrained',descriptor)


def selected_pi0_libero(profile,out,paths,smoke):
    """Build the reference and component ablations from one public config."""
    config=json.loads((ROOT/profile['options']['libero_base_config']).read_text())
    variant=profile['options']['variant']
    implementation=config['variants'][variant]
    runtime=ROOT/implementation['runtime']
    module=load(runtime/implementation['evaluator'])
    # Frozen sources retain their original paths as provenance. Resolve every
    # operational path inside this portable bundle instead.
    module.ROOT=CODE/'Π0'
    shared=config['shared']
    common=['--state-project',runtime/implementation['state'],
            '--checkpoint',paths['pi0_libero_checkpoint'],
            '--tokenizer-model',Path(paths['pi0_tokenizer'])/'tokenizer.model',
            '--calibration-root',ROOT/'assets/libero_calibration',
            '--summary-only','--resume']
    for key,value in shared.items():
        if value is None:continue
        option='episodes' if key=='episodes_per_task' else key.replace('_','-')
        common+=['--'+option,1 if smoke and key=='episodes_per_task' else value]
    if variant=='single_ewma':
        common+=['--single-ewma-alpha',config['single_ewma']['alpha']]
    else:
        for key,value in config['dual_ewma'].items():
            common+=['--'+key.replace('_','-'),value]
    context=nullcontext() if os.environ.get('VTR_COPY_CHECK_ARGS')=='1' else cache_pi0()
    with context:
        for suite in (SUITES[:1] if smoke else SUITES):
            for task in (range(1) if smoke else range(10)):
                call(module,common+['--suite',suite,'--task-id',task,
                     '--max-steps',config['max_steps'][suite],
                     '--output-dir',out/suite/f'task_{task:02d}'])


def pi0_libero(profile,out,paths,smoke):
    if profile.get('options',{}).get('libero_base_config'):
        return selected_pi0_libero(profile,out,paths,smoke)
    id=profile['id']
    checkpoint=paths['pi0_libero_checkpoint']
    tokenizer=Path(paths['pi0_tokenizer'])/'tokenizer.model'
    if id.endswith('_autohorizon'):
        module=load(CODE/'autohorizon/examples/libero/eval_lerobot_pi0_autohorizon.py')
        module.TOKENIZER=tokenizer
        args=['--checkpoint',checkpoint,'--output',out,'--trials',1 if smoke else 50,'--seed',7]
        if smoke:args+=['--suites','libero_spatial','--task-ids',0]
        return call(module,args)
    module=load(CODE/('AAC/eval_pi0_libero.py' if id.endswith('_aac') else 'Π0/run_libero_state_chunk.py'))
    common=['--checkpoint',checkpoint,'--tokenizer-model',tokenizer,'--episodes',1 if smoke else 50,'--seed',7]
    if id.endswith('_aac'):
        common+=['--num-samples',8,'--sample-batch-size',8,'--max-horizon',50,'--min-horizon',2,'--move-threshold',.2,'--resume']
    else:
        common+=['--calibration-root',ROOT/'assets/libero_calibration','--summary-only','--resume']
    for suite in (SUITES[:1] if smoke else SUITES):
        for task in (range(1) if smoke else range(10)):
            args=common+['--suite',suite,'--task-id',task,'--output-dir',out/suite/f'task_{task:02d}']
            if id=='pi0_libero_fixed50':
                args+=['--fixed-chunk','--fixed-chunk-length',50,'--state-project',CODE/'state']
            elif id=='pi0_libero_pace':
                calibration=json.loads((ROOT/'assets/pace_calibration.json').read_text())[f'{suite}/task_{task:02d}']
                args+=['--pace','--pace-source',CODE/'PACE/pace/src','--pace-threshold',calibration['threshold'],
                       '--pace-fps',20,'--pace-max-horizon',50]
            elif not id.endswith('_aac'):
                raise ValueError('Unsupported LIBERO profile: '+id)
            call(module,args)


def matched_timing(out,smoke,gpu):
    module=load(ROOT/'tools/benchmark_libero_timing.py','matched_timing')
    args=['--output',out,'--gpu',gpu]
    if smoke:args+=['--episodes',1,'--suites','libero_spatial','--task-ids',0]
    return call(module,args)


def dp(profile,out,paths,smoke):
    base=CODE/'DP/diffusion_policy'
    if profile['benchmark']=='metaworld':
        module=load(base/'eval_metaworld20.py')
        module.ENV_CONFIG=ROOT/'assets/metaworld_config.json'
        module.SIM_PYTHON=paths['pi0_python']
        args=['--checkpoint',paths['dp_metaworld_checkpoint'],'--output',out,'--episodes',1 if smoke else 40,'--seed',1000]
        if smoke:args+=['--task','reach-v3']
        if profile['id'].endswith('_vtr'):
            args+=['--state-project',CODE/'state2','--calibration-path',ROOT/'assets/dp_meta_calibration.json',
                   '--coarse-chunk',20,'--fine-chunk-max',10,'--minimum-prefix',10,
                   '--enter-ratio',.65,'--exit-ratio',1.2,'--enter-confirm',3,'--exit-confirm',3,
                   '--adaptive-quantum',5,'--horizon-smoothing',1,'--max-horizon-change',10,'--warmup-queries',0]
        return call(module,args)
    state=profile['id'].endswith('_vtr')
    module=load(base/('eval_libero_multitask_state.py' if state else 'eval_libero_multitask.py'))
    args=['--checkpoint',paths['dp_libero_checkpoint'],'--output',out,'--trials',1 if smoke else 50,
          '--seed',7,'--device','cuda:0','--action-offset',1]
    if smoke:args+=['--suites','libero_spatial','--task-ids',0]
    if state:
        args+=['--state-project',CODE/'state2','--calibration-root',ROOT/'assets/libero_calibration',
               '--coarse-chunk',20,'--fine-chunk-max',10,'--minimum-prefix',5,
               '--enter-ratio',.75,'--exit-ratio',1.2,'--enter-confirm',4,'--exit-confirm',5,
               '--adaptive-quantum',5,'--horizon-smoothing',1,'--max-horizon-change',10,'--warmup-queries',0]
    else:args+=['--action-chunk',20]
    call(module,args)


def pi0_metaworld(profile,out,paths,smoke,gpu):
    checkpoint=paths['pi0_metaworld_checkpoint']
    common=[f'--policy.path={checkpoint}','--policy.device=cuda','--policy.compile_model=false',
            '--env.type=metaworld','--env.obs_type=pixels_agent_pos',
            '--eval.batch_size=1',f'--eval.n_episodes={1 if smoke else 40}','--seed=1000','--rename_map={}']
    if profile['id'].endswith('_fixed50'):
        os.environ.update(PI0_RESIDENT_OUTPUT=str(out),PI0_RESIDENT_STEPS='50',PI0_RESIDENT_GPU=str(gpu),
                          PI0_MODEL_LOAD_METHOD='original_gpu',PI0_ADAPTER_STAGING='cuda')
        module=load(CODE/'Π0/eval_pi0_metaworld_resident.py')
        module.evaluation.make_policy=module.checked_make_policy
        module.PI0Policy.predict_action_chunk=module.checked_predict
        module.MetaworldEnv.step=module.checked_step
        module.evaluation.rollout=module.rollout
        if not smoke:module.evaluation.run_one=module.run_one
        args=common+['--policy.n_action_steps=50','--env.task='+('reach-v3' if smoke else 'easy,medium,hard,very_hard'),
                     '--env.max_parallel_tasks=1',f'--output_dir={out}']
        call(module.evaluation,args)
        if os.environ.get('VTR_COPY_CHECK_ARGS')!='1':
            expected=1 if smoke else 2000
            if len(module.EPISODES)!=expected:raise ValueError('Incomplete fixed MetaWorld evaluation')
            progress=json.loads((out/'progress.json').read_text())
            progress.update(status='complete',episodes_total=expected)
            module.atomic_json(out/'progress.json',progress)
    else:
        config=profile['options']['scheduler'].copy()
        os.environ['PI0_MT_STATE2_CONFIG']=json.dumps(config)
        os.environ['PI0_MT_STATE2_CLIP_ACTIONS']='0'
        os.environ['PI0_MT_STATE2_TRACE']=str(out/'state2_chunks.jsonl')
        module=load(CODE/'Π0/eval_pi0_metaworld_state2.py')
        if os.environ.get('VTR_COPY_CHECK_ARGS')=='1':
            print('EFFECTIVE SCHEDULER:',json.dumps(module.CONFIG.__dict__,sort_keys=True))
        module.evaluation.rollout=module.rollout
        # Four fresh Python processes preserve the original per-group seed/model protocol.
        # The outer launcher calls this worker once per group using an env selector.
        group=os.environ.get('VTR_COPY_META_GROUP','reach-v3' if smoke else 'easy')
        module.TRACE_PATH=out/'state2_chunks.jsonl'
        call(module.evaluation,common+[f'--env.task={group}',f'--output_dir={out}'])


def fastwam(profile,out,paths,smoke):
    local=load(CODE/'fastwam/inference/local_wan.py','local_wan')
    local.CHECKPOINT=Path(paths['fastwam_checkpoint'])
    state=profile['id'].endswith('_vtr')
    if state:
        adapter=load(CODE/'fastwam/inference/state2_fastwam.py','state2_fastwam')
        # The original module inserts a retired path; the active import is already
        # resolved from our frozen State2 package before it is imported below.
        file=CODE/'fastwam/inference/run_eval_state2.py'
        text=file.read_text().replace('Path("/mnt/disk/TaoKeyu/state/state/cache/libero_calibration")',
                                     'Path('+repr(str(ROOT/'assets/libero_calibration'))+')')
        text=text.replace('Path("/mnt/disk/TaoKeyu/state2/src/state_chunk/scheduler.py")',
                          'Path('+repr(str(CODE/'state2/src/state_chunk/scheduler.py'))+')')
        # Execute the verbatim evaluator with only its two resource paths rebound.
        module=type(sys)('fastwam_state2_evaluator');module.__file__=str(file);sys.modules[module.__name__]=module
        exec(compile(text,str(file),'exec'),module.__dict__)
    else:module=load(CODE/'fastwam/inference/run_eval_persistent.py')
    args=[f'--policy.path={paths["fastwam_checkpoint"]}','--policy.device=cuda','--policy.dtype=bfloat16',
          '--policy.n_action_steps=30','--env.type=libero','--env.task=libero_spatial',
          '--env.observation_height=224','--env.observation_width=224','--env.num_steps_wait=30',
          '--env.episode_length=400','--eval.batch_size=1','--eval.use_async_envs=false',
          '--eval.max_episodes_rendered=0',f'--eval.n_episodes={1 if smoke else 50}','--seed=42',f'--output_dir={out}']
    if smoke:
        # The persistent evaluator's loop is bounded independently of env.task_ids.
        persistent=sys.modules.get('run_eval_persistent',module)
        persistent.SUITES=('libero_spatial',)
        # Full 10 tasks is deliberately not called a one-task smoke run.
        persistent.range=lambda n:range(min(n,1))
    call(module,args)


def main():
    p=argparse.ArgumentParser();p.add_argument('experiment');p.add_argument('--output',type=Path,required=True)
    p.add_argument('--gpu',type=int,required=True);p.add_argument('--smoke',action='store_true');args=p.parse_args()
    paths=json.loads((ROOT/'runtime/paths.json').read_text())
    from runtime_support import local_simulator_log
    local_simulator_log(args.output)
    profile=next(x for x in json.loads((ROOT/'experiments.json').read_text()) if x['id']==args.experiment)
    if profile['family']=='fastwam':sys.path.insert(0,str(CODE/'state2/src'))
    if profile['family']=='fastwam':
        import state_chunk  # Freeze this run's scheduler before archived absolute-path inserts.
    import torch
    limit=int(os.environ.get('VTR_COPY_THREADS','4'))
    set_threads=torch.set_num_threads
    set_threads(limit)
    # Archived entries can request four threads internally; respect a lower caller limit.
    torch.set_num_threads=lambda count:set_threads(min(int(count),limit))
    if profile.get('kind')=='matched_timing':matched_timing(args.output,args.smoke,args.gpu)
    elif profile['family']=='dp':dp(profile,args.output,paths,args.smoke)
    elif profile['family']=='fastwam':fastwam(profile,args.output,paths,args.smoke)
    elif profile['benchmark']=='libero':pi0_libero(profile,args.output,paths,args.smoke)
    else:pi0_metaworld(profile,args.output,paths,args.smoke,args.gpu)


if __name__=='__main__':main()
