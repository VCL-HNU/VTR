#!/usr/bin/env python3
"""Matched LIBERO timing on an idle RTX A6000, using one resident pi0 model.

Adapted from VTR/tools/benchmark_libero_timing.py. Methods execute in rotating
order for matched task/initial-state/seed cases; they do not run concurrently.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict
from datetime import datetime, timezone
import fcntl
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import signal
import statistics
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
import xml.etree.ElementTree as ET

ROOT=Path(__file__).resolve().parents[1]
METHODS=('H50','PACE','AutoHorizon','AAC','VTR')
SUITES=('libero_spatial','libero_object','libero_goal','libero_10')
INITIAL_STATE_ATOL=1e-5


def parse_args():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--gpu',type=int,required=True,help='Physical index of an idle NVIDIA RTX A6000')
    parser.add_argument('--episodes',type=int,default=50)
    parser.add_argument('--seed',type=int,default=7)
    parser.add_argument('--suites',nargs='+',choices=SUITES,default=list(SUITES))
    parser.add_argument('--task-ids',nargs='+',type=int,default=list(range(10)))
    parser.add_argument('--methods',nargs='+',choices=METHODS,default=list(METHODS))
    parser.add_argument('--warmup-queries',type=int,default=3)
    args=parser.parse_args()
    if not 1<=args.episodes<=50 or args.warmup_queries<1:
        parser.error('Use 1..50 episodes and at least one warmup query')
    if any(t<0 or t>9 for t in args.task_ids):parser.error('Task IDs must be 0..9')
    for values in (args.suites,args.task_ids,args.methods):
        if len(values)!=len(set(values)):parser.error('Repeated suite, task or method')
    return args


def utc():
    return datetime.now(timezone.utc).isoformat()


def scheduler_parameters():
    config=json.loads((ROOT/'ablation_config.json').read_text())
    shared=config['shared']
    if shared['first_chunk_length'] is not None or shared['first_chunk_max_length'] is not None:
        raise ValueError('Matched timing requires the configured default first chunk')
    return dict(native_horizon=shared['coarse_horizon'],h_min=shared['minimum_execution_length'],
                fine_horizon_max=shared['fine_horizon_max'],adaptive_horizon_high=shared['adaptive_horizon_high'],
                adaptive_horizon_quantum=5,horizon_smoothing=shared['horizon_smoothing'],
                max_horizon_change=shared['max_horizon_change'],enter_ratio=shared['enter_ratio'],
                exit_ratio=shared['exit_ratio'],enter_confirm=shared['enter_confirm'],
                exit_confirm=shared['exit_confirm'],warmup_queries=shared['warmup_queries'],
                epsilon_fraction=.05,**config['dual_ewma'])


def parse_gpu_xml(text):
    gpu=ET.fromstring(text).find('gpu')
    if gpu is None:raise RuntimeError('nvidia-smi did not return a GPU')
    def number(path):
        value=gpu.findtext(path)
        if not value or value.strip()=='N/A':raise RuntimeError('Unavailable GPU field: '+path)
        return float(value.split()[0].rstrip('%'))
    pids=[]
    for process in gpu.findall('./processes/process_info'):
        pid=process.findtext('pid')
        if pid and pid.isdigit():pids.append(int(pid))
    return {'name':gpu.findtext('product_name'),'uuid':gpu.findtext('uuid'),
            'utilization_percent':number('utilization/gpu_util'),
            'memory_used_mib':number('fb_memory_usage/used'),'process_pids':pids}


def gpu_state(gpu):
    xml=subprocess.check_output(['nvidia-smi','-i',str(gpu),'-q','-x'],text=True,timeout=10)
    return parse_gpu_xml(xml)


def require_a6000(state,*,idle=False,own_pid=None):
    if (state['name'] or '').strip() not in {'NVIDIA RTX A6000','RTX A6000'}:
        raise RuntimeError('Timing requires an NVIDIA RTX A6000; detected '+str(state['name']))
    if not state['uuid']:raise RuntimeError('GPU UUID unavailable')
    others=[pid for pid in state['process_pids'] if pid!=own_pid]
    if others:raise RuntimeError('Timing requires exclusive use of an idle A6000; other GPU processes: '+str(others))
    if idle and (state['utilization_percent']>5 or state['memory_used_mib']>256):
        raise RuntimeError('A6000 is not idle: utilization or memory exceeds the startup threshold')


class ExclusiveGuard(threading.Thread):
    def __init__(self,output,uuid):
        super().__init__(daemon=True)
        self.output=output;self.uuid=uuid;self.stop_event=threading.Event();self.violation=None
    def run(self):
        with (self.output/'resources.jsonl').open('a',buffering=1) as stream:
            while not self.stop_event.is_set():
                try:
                    state=gpu_state(self.uuid)
                    require_a6000(state,own_pid=os.getpid())
                    if state['uuid']!=self.uuid:raise RuntimeError('Physical GPU changed')
                    stream.write(json.dumps({'at_utc':utc(),**state})+'\n')
                except Exception as error:
                    self.violation=str(error)
                    stream.write(json.dumps({'at_utc':utc(),'violation':self.violation})+'\n')
                    return
                self.stop_event.wait(1)


def check_run(stopped,guard):
    if stopped.is_set():raise InterruptedError('Stop requested')
    if guard.violation:raise RuntimeError('Timing stopped after a resource-check failure: '+guard.violation)


def query(c,method,observation,prompt,scheduler,pace_data):
    c.torch.cuda.synchronize()
    started=time.perf_counter();decision=None
    if method=='AutoHorizon':
        actions,horizon,_=c.infer_attention(c.policy,c.preprocessor,c.postprocessor,observation,prompt)
    elif method=='AAC':
        normalized,samples=c.sample(c.policy,c.preprocessor,c.postprocessor,c.observation(observation,prompt),8,8)
        chosen=c.select_aac(normalized,samples,max_horizon=50,min_horizon=2,move_threshold=.2,sample_selector='first')
        actions=samples[chosen.sample_id];horizon=chosen.horizon
    else:
        batch=c.preprocessor(c.observation(observation,prompt))
        with c.torch.inference_mode():
            normalized=c.policy.predict_action_chunk(batch)
            actions=c.postprocessor(normalized).squeeze(0).numpy()
        if method=='PACE':
            horizon=c.select_pace(actions,pace_data['threshold'],c.pace_config(**pace_data['config']),c.pace_selector,50)
        elif method=='VTR':
            decision=scheduler.select_horizon(actions);horizon=decision.horizon
        elif method=='H50':horizon=50
        else:raise ValueError(method)
    c.torch.cuda.synchronize();seconds=time.perf_counter()-started
    if actions.shape!=(50,7) or not c.np.isfinite(actions).all() or not 1<=int(horizon)<=50:
        raise RuntimeError('Invalid action chunk or horizon for '+method)
    return actions,int(horizon),decision,seconds


def timing_statistics(records):
    grouped=defaultdict(list)
    for record in records:grouped[record['method']].append(record)
    def metrics(rows):
        successful=[row['elapsed_seconds'] for row in rows if row['success']]
        return {'episodes':len(rows),'successes':len(successful),
                        'mean_all_seconds':statistics.mean(row['elapsed_seconds'] for row in rows),
                        'mean_success_seconds':statistics.mean(successful) if successful else None,
                        'median_success_seconds':statistics.median(successful) if successful else None,
                        'mean_planning_seconds':statistics.mean(row['planning_seconds'] for row in rows),
                        'mean_environment_seconds':statistics.mean(row['environment_seconds'] for row in rows)}
    result={}
    for method,rows in grouped.items():
        result[method]=metrics(rows)
        result[method]['suites']={suite:metrics(selected) for suite in SUITES
                                 if (selected:=[row for row in rows if row.get('suite')==suite])}
    return result


def main():
    args=parse_args()
    state=gpu_state(args.gpu)
    require_a6000(state,idle=True,own_pid=os.getpid())
    uuid=state['uuid']
    locks=ROOT/'runtime/gpu_locks';locks.mkdir(parents=True,exist_ok=True)
    lock=(locks/(uuid+'.lock')).open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for _ in range(2):
        time.sleep(.5);state=gpu_state(uuid);require_a6000(state,idle=True,own_pid=os.getpid())
    os.environ.update(CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES=str(args.gpu),
                      MUJOCO_GL='egl',PYOPENGL_PLATFORM='egl',MUJOCO_EGL_DEVICE_ID=str(args.gpu))
    vendor=Path('/usr/share/glvnd/egl_vendor.d/10_nvidia.json')
    if vendor.exists():os.environ['__EGL_VENDOR_LIBRARY_FILENAMES']=str(vendor)
    for name in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:
        os.environ[name]='1'
    os.environ['LIBERO_CONFIG_PATH']=str(ROOT/'runtime/libero_pi0')
    base=json.loads((ROOT/'ablation_config.json').read_text())
    state_source=ROOT/base['variants']['full']['runtime']/base['variants']['full']['state']/'src'
    for source in [ROOT/'code/Π0/lerobot/src',ROOT/'code/Π0/transformers-openpi/src',ROOT/'code/Π0',
                   state_source,ROOT/'code/AAC',ROOT/'code/autohorizon/examples/libero']:
        sys.path.insert(0,str(source))
    output=args.output.resolve()
    output.mkdir(parents=True,exist_ok=True)
    allowed={'reproduction_manifest.json','launcher.log','robosuite.log'}
    if any(p.name not in allowed for p in output.iterdir()):
        raise FileExistsError('Use a fresh timing output directory')
    stopped=threading.Event()
    for signum in (signal.SIGINT,signal.SIGTERM):signal.signal(signum,lambda *_:stopped.set())
    guard=ExclusiveGuard(output,uuid);guard.start();records=[]
    expected=len(args.methods)*len(args.suites)*len(args.task_ids)*args.episodes
    write_json=None
    try:
        import numpy as np
        import torch
        from run_libero_state_chunk import SUITE_MAX_STEPS,policy_observation,task_calibration,write_json_atomic
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.pi0 import PI0Policy
        from transformers import GemmaTokenizer
        from libero.libero import benchmark,get_libero_path
        from libero.libero.envs import OffScreenRenderEnv
        from state_chunk import Scheduler,SchedulerConfig,Calibration,CartesianDecoder
        from pace_libero import load_pace,select_libero_horizon
        from eval_pi0_libero import sample_chunks
        from aac_pi0 import select_chunk
        from eval_lerobot_pi0_autohorizon import infer_chunk
        write_json=write_json_atomic
        torch.set_num_threads(1)
        if torch.get_num_interop_threads()!=1:torch.set_num_interop_threads(1)
        torch.cuda.set_device(0)
        actual=str(torch.cuda.get_device_properties(0).uuid).replace('GPU-','').replace('-','').lower()
        if actual!=uuid.replace('GPU-','').replace('-','').lower():raise RuntimeError('Wrong physical CUDA device')
        paths=json.loads((ROOT/'runtime/paths.json').read_text())
        checkpoint=Path(paths['pi0_libero_checkpoint'])
        scheduler_config=SchedulerConfig(**scheduler_parameters())
        pace_config,pace_selector,_=load_pace(ROOT/'code/PACE/pace/src')
        pace_calibration=json.loads((ROOT/'assets/pace_calibration.json').read_text())
        check_run(stopped,guard)
        policy_config=PreTrainedConfig.from_pretrained(checkpoint)
        policy_config.device='cuda';policy_config.compile_model=False;policy_config.gradient_checkpointing=False
        tokenizer=GemmaTokenizer(vocab_file=str(Path(paths['pi0_tokenizer'])/'tokenizer.model'))
        policy=PI0Policy.from_pretrained(checkpoint,config=policy_config).eval()
        preprocessor,postprocessor=make_pre_post_processors(policy_cfg=policy_config,pretrained_path=checkpoint,
            dataset_stats=None,preprocessor_overrides={'tokenizer_processor':{'tokenizer':tokenizer},'device_processor':{'device':'cuda'}})
        c=SimpleNamespace(np=np,torch=torch,policy=policy,preprocessor=preprocessor,postprocessor=postprocessor,
                          observation=policy_observation,infer_attention=infer_chunk,sample=sample_chunks,
                          select_aac=select_chunk,select_pace=select_libero_horizon,pace_config=pace_config,pace_selector=pace_selector)
        check_run(stopped,guard)
        write_json(output/'timing_manifest.json',{'created_at_utc':utc(),'physical_gpu':args.gpu,'gpu_uuid':uuid,
            'gpu_name':state['name'],'requires_idle_a6000':True,'methods':args.methods,'suites':args.suites,
            'task_ids':args.task_ids,'episodes_per_task':args.episodes,'expected_episodes':expected,
            'seed':args.seed,'checkpoint':str(checkpoint),'vtr_scheduler':asdict(scheduler_config),
            'policy_dtype':str(policy_config.dtype),'num_inference_steps':policy_config.num_inference_steps,
            'model_loads':1,'execution':'one resident model; sequential, rotating methods per matched initial state',
            'gpu_checks':'three idle samples before loading; one-second process monitoring; no scheduler-level reservation',
            'renderer':'NVIDIA EGL hardware rendering','warmup_queries_per_method':args.warmup_queries,
            'timing':'CUDA-synchronized wall time after reset and 10 settling actions; includes preprocessing, policy, selection, stepping and rendering; excludes model loading, reset, warmup and output I/O',
            'aac':{'num_samples':8,'sample_batch_size':8,'min_horizon':2,'max_horizon':50,'move_threshold':.2}})
        def seed_episode(episode):
            random.seed(args.seed+episode);np.random.seed(args.seed+episode)
            torch.manual_seed(args.seed+episode);torch.cuda.manual_seed_all(args.seed+episode);policy.reset()
        def new_env(task):
            return OffScreenRenderEnv(bddl_file_name=str(Path(get_libero_path('bddl_files'))/task.problem_folder/task.bddl_file),
                                      camera_heights=256,camera_widths=256,render_gpu_device_id=args.gpu)
        warmed=False
        for suite_index,suite_name in enumerate(args.suites):
            suite=benchmark.get_benchmark_dict()[suite_name]()
            for task_id in args.task_ids:
                check_run(stopped,guard)
                task=suite.get_task(task_id)
                pace_data=pace_calibration[f'{suite_name}/task_{task_id:02d}']
                calibration,_=task_calibration(ROOT/'assets/libero_calibration',task.language,Calibration)
                decoder=CartesianDecoder('delta',dt=calibration.decoder_signature['dt'],translation_indices=tuple(calibration.decoder_signature['translation_indices']))
                states_file=Path(get_libero_path('init_states'))/task.problem_folder/task.init_states_file
                initial_states=torch.load(states_file,weights_only=False)
                if len(initial_states)<args.episodes:raise ValueError('Insufficient unique initial states')
                if not warmed:
                    seed_episode(0);env=new_env(task)
                    try:
                        env.seed(args.seed);env.reset();observation=env.set_init_state(initial_states[0])
                        for _ in range(10):observation,_,_,_=env.step([0.]*6+[-1.])
                        from OpenGL.GL import glGetString,GL_RENDERER,GL_VENDOR
                        renderer=glGetString(GL_RENDERER).decode();gl_vendor=glGetString(GL_VENDOR).decode()
                        if 'NVIDIA' not in gl_vendor or 'A6000' not in renderer or 'llvmpipe' in renderer.lower():
                            raise RuntimeError('RTX A6000 hardware renderer required: '+gl_vendor+' '+renderer)
                        write_json(output/'renderer.json',{'backend':'egl','renderer':renderer,'vendor':gl_vendor,'physical_gpu':args.gpu})
                        for method in args.methods:
                            for _ in range(args.warmup_queries):
                                check_run(stopped,guard);seed_episode(0)
                                scheduler=Scheduler(calibration,decoder=decoder,config=scheduler_config) if method=='VTR' else None
                                query(c,method,observation,task.language,scheduler,pace_data)
                        warmed=True
                    finally:env.close();gc.collect()
                for episode in range(args.episodes):
                    offset=(suite_index*10+task_id+episode)%len(args.methods)
                    order=args.methods[offset:]+args.methods[:offset]
                    matched_pre_hash=None;matched_values=None
                    for method in order:
                        check_run(stopped,guard);seed_episode(episode);env=new_env(task)
                        try:
                            env.seed(args.seed+episode);env.reset();observation=env.set_init_state(initial_states[episode])
                            pre_hash=hashlib.sha256(np.asarray(env.get_sim_state()).tobytes()).hexdigest()
                            for _ in range(10):observation,_,_,_=env.step([0.]*6+[-1.])
                            initial=np.asarray(env.get_sim_state(),dtype=np.float64).copy()
                            if not np.isfinite(initial).all():raise RuntimeError('Nonfinite initial simulator state')
                            if matched_values is None:matched_values=initial.copy();matched_pre_hash=pre_hash
                            if pre_hash!=matched_pre_hash or initial.shape!=matched_values.shape:
                                raise RuntimeError('Matched initial states differ')
                            difference=float(np.max(np.abs(initial-matched_values)))
                            warning=f'Post-settling state difference {difference:.9g}' if difference>INITIAL_STATE_ATOL else None
                            seed_episode(episode)
                            scheduler=Scheduler(calibration,decoder=decoder,config=scheduler_config) if method=='VTR' else None
                            chunks=[];selected=[];steps=0;success=False;planning=environment=0.
                            check_run(stopped,guard);torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize()
                            started=time.perf_counter()
                            while not success and steps<SUITE_MAX_STEPS[suite_name]:
                                check_run(stopped,guard)
                                actions,horizon,decision,seconds=query(c,method,observation,task.language,scheduler,pace_data)
                                planning+=seconds;selected.append(horizon);committed=0;env_started=time.perf_counter()
                                try:
                                    for action in actions[:horizon]:
                                        if steps>=SUITE_MAX_STEPS[suite_name]:break
                                        observation,_,done,_=env.step(action.tolist())
                                        replan=scheduler.commit(action[None,:],decision) if scheduler else False
                                        steps+=1;committed+=1;success=bool(done)
                                        if success or (replan and committed>=scheduler_config.h_min):break
                                finally:
                                    if scheduler and scheduler.has_pending_decision:scheduler.discard(decision)
                                environment+=time.perf_counter()-env_started;chunks.append(committed)
                            torch.cuda.synchronize();elapsed=time.perf_counter()-started
                            check_run(stopped,guard)
                            record={'method':method,'suite':suite_name,'task_id':task_id,'task':task.language,
                                    'episode':episode,'seed':args.seed+episode,'success':success,'steps':steps,
                                    'chunks':len(chunks),'chunk_lengths':chunks,'selected_chunk_lengths':selected,
                                    'elapsed_seconds':elapsed,'planning_seconds':planning,'environment_seconds':environment,
                                    'peak_active_cuda_gib':torch.cuda.max_memory_allocated()/1024**3,
                                    'initial_sim_state_values':initial.tolist(),'pre_settle_sim_state_sha256':pre_hash,
                                    'initial_state_max_abs_difference':difference,'initial_state_warning':warning,
                                    'completed_at_utc':utc()}
                            path=output/'episodes'/method/suite_name/f'task_{task_id:02d}'/f'episode_{episode:03d}.json'
                            path.parent.mkdir(parents=True,exist_ok=True);write_json(path,record);records.append(record)
                            write_json(output/'progress.json',{'status':'running','completed':len(records),'expected':expected,
                                'method':method,'suite':suite_name,'task_id':task_id,'episode':episode,'pid':os.getpid()})
                            print(f'[{len(records)}/{expected}] {method} {suite_name}/task_{task_id:02d} episode={episode} time={elapsed:.3f}s',flush=True)
                        finally:env.close();gc.collect()
        check_run(stopped,guard)
        require_a6000(gpu_state(uuid),own_pid=os.getpid())
        write_json(output/'timing_summary.json',{'status':'complete','completed':len(records),'expected':expected,
                   'units':'seconds','methods':timing_statistics(records)})
        write_json(output/'progress.json',{'status':'complete','completed':len(records),'expected':expected,'at_utc':utc()})
    except BaseException as error:
        if write_json:write_json(output/'progress.json',{'status':'interrupted' if isinstance(error,InterruptedError) else 'failed',
                    'completed':len(records),'expected':expected,'error':str(error),'at_utc':utc()})
        raise
    finally:
        guard.stop_event.set();guard.join(timeout=12);lock.close()


if __name__=='__main__':main()
