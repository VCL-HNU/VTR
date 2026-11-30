#!/usr/bin/env python3
"""Check all selected LIBERO task arguments without historical outcomes or GPU work."""
import ast
from contextlib import nullcontext
from dataclasses import asdict
import json
from pathlib import Path
import sys

import worker

ROOT=Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text())


def main():
    profiles=read(ROOT/'experiments.json')
    selected=[p for p in profiles if p.get('options',{}).get('libero_base_config')]
    config=read(ROOT/'ablation_config.json')
    assert len(selected)==4
    assert config['aliases']['ablation_vtr']=='pi0_libero_vtr'
    shared=config['shared']
    expected={
        'native_horizon':shared['coarse_horizon'],
        'h_min':shared['minimum_execution_length'],
        'adaptive_horizon_low':shared['fine_horizon_max'],
        'adaptive_horizon_high':shared['adaptive_horizon_high'],
        'fine_horizon_max':shared['fine_horizon_max'],
        'adaptive_horizon_quantum':5,
        'horizon_smoothing':shared['horizon_smoothing'],
        'max_horizon_change':shared['max_horizon_change'],
        'alpha_fast':config['dual_ewma']['alpha_fast'],
        'alpha_slow':config['dual_ewma']['alpha_slow'],
        'enter_ratio':shared['enter_ratio'],
        'enter_confirm':shared['enter_confirm'],
        'exit_ratio':shared['exit_ratio'],
        'exit_confirm':shared['exit_confirm'],
        'epsilon_fraction':.05,
        'warmup_queries':shared['warmup_queries'],
    }
    paths_file=ROOT/'runtime/paths.json'
    if not paths_file.exists():paths_file=ROOT/'paths.local.json'
    if not paths_file.exists():paths_file=ROOT/'paths.example.json'
    paths=read(paths_file)
    for key in ['pi0_libero_checkpoint','pi0_tokenizer']:
        path=Path(paths[key])
        paths[key]=str(path if path.is_absolute() else ROOT/path)
    report={'status':'PASS','gpu_inference_started':False,'profiles':{}}
    original_call=worker.call
    original_cache=worker.cache_pi0
    worker.cache_pi0=nullcontext
    pipeline=None
    try:
        for profile in selected:
            variant=profile['options']['variant']
            for name in list(sys.modules):
                if name=='state_chunk' or name.startswith('state_chunk.'):
                    del sys.modules[name]
            seen=[]
            def inspect(module,args,function='main'):
                nonlocal pipeline
                if not hasattr(module,'parse_args'):return
                old=sys.argv
                try:
                    sys.argv=[module.__file__,*map(str,args)]
                    parsed=module.parse_args()
                finally:sys.argv=old
                assert parsed.seed==7 and parsed.episodes==50
                assert parsed.first_chunk_length is None
                assert getattr(parsed,'first_chunk_max_length',None) is None
                assert not parsed.fixed_chunk and not parsed.pace and not parsed.cycle_init_states
                assert parsed.max_steps==config['max_steps'][parsed.suite]
                assert parsed.checkpoint.resolve()==Path(paths['pi0_libero_checkpoint']).resolve()
                assert parsed.tokenizer_model.resolve()==(Path(paths['pi0_tokenizer'])/'tokenizer.model').resolve()
                assert parsed.calibration_root.resolve()==(ROOT/'assets/libero_calibration').resolve()
                calibration_type,decoder_type,scheduler_type,config_type=module.load_state_chunk(parsed.state_project)
                if hasattr(module,'scheduler_config_from_args'):
                    actual=asdict(module.scheduler_config_from_args(parsed,config_type))
                else:
                    fields={'native_horizon':parsed.coarse_horizon,'h_min':parsed.minimum_execution_length,
                            'fine_horizon_max':parsed.fine_horizon_max,'adaptive_horizon_high':parsed.adaptive_horizon_high,
                            'enter_ratio':parsed.enter_ratio,'exit_ratio':parsed.exit_ratio,
                            'enter_confirm':parsed.enter_confirm,'exit_confirm':parsed.exit_confirm,
                            'horizon_smoothing':parsed.horizon_smoothing,'max_horizon_change':parsed.max_horizon_change,
                            'warmup_queries':parsed.warmup_queries}
                    if variant=='single_ewma':fields['alpha']=parsed.single_ewma_alpha
                    else:fields.update(alpha_fast=parsed.alpha_fast,alpha_slow=parsed.alpha_slow)
                    actual=asdict(config_type(**fields))
                wanted=expected.copy()
                if variant=='single_ewma':
                    del wanted['alpha_fast'];del wanted['alpha_slow']
                    wanted.update(alpha=.60,detector='single_ewma_previous')
                assert actual==wanted,(profile['id'],actual,wanted)
                source=Path(module.__file__).read_text()
                tree=ast.parse(source)
                functions={node.name:ast.dump(node,include_attributes=False)
                           for node in tree.body if isinstance(node,ast.FunctionDef)
                           and node.name in ('axis_angle','policy_observation')}
                if pipeline is None:pipeline=functions
                assert functions==pipeline,'Observation pipeline differs'
                assert 'episode_seed = args.seed + episode' in source
                assert 'torch.manual_seed(episode_seed)' in source
                assert 'env.seed(args.seed)' in source
                assert 'env.set_init_state(initial_states[init_state_index])' in source
                seen.append((parsed.suite,parsed.task_id))
            worker.call=inspect
            worker.pi0_libero(profile,ROOT/'runtime/selection_validation'/profile['id'],paths,False)
            assert set(seen)=={(s,t) for s in worker.SUITES for t in range(10)} and len(seen)==40
            if variant!='full':
                assert profile['status']=='configured'
            report['profiles'][profile['id']]={'variant':variant,'tasks_checked':len(seen),'passed':True}
    finally:
        worker.call=original_call;worker.cache_pi0=original_cache
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
