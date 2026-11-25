"""Evaluate the last MT50 DP EMA checkpoint with aligned fixed20 execution."""
import argparse
import collections
from dataclasses import asdict
import gc
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

import dill
import hydra
import numpy as np
from omegaconf import OmegaConf
from PIL import Image
import torch
from metaworld_eval_bridge import receive, send

ROOT = Path(__file__).resolve().parent
ENV_CONFIG = Path('/mnt/disk/TaoKeyu/Π0/lerobot/src/lerobot/envs/metaworld_config.json')
SIM_PYTHON = '/mnt/disk/TaoKeyu/Π0/.conda/bin/python'


def write_json(path, data):
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False))
    temporary.replace(path)


def summarize(out, records, manifest):
    def stats(rows):
        n = len(rows)
        successes = sum(r['success'] for r in rows)
        return {'episodes': n, 'successes': successes, 'success_rate': successes/n if n else None}
    summary = {'complete': len(records) == manifest['expected_episodes'],
               'checkpoint': manifest['checkpoint'], 'state_key': manifest['state_key'],
               'overall': stats(records), 'by_difficulty': {}, 'by_task': {}}
    for difficulty in manifest['difficulty_groups']:
        summary['by_difficulty'][difficulty] = stats([r for r in records if r['difficulty'] == difficulty])
    for task in manifest['task_mapping']:
        summary['by_task'][task['task']] = stats([r for r in records if r['task'] == task['task']])
    write_json(out/'summary.json', summary)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--episodes', type=int, default=10)
    p.add_argument('--seed', type=int, default=1000)
    p.add_argument('--task', help='Optional single task smoke evaluation')
    p.add_argument('--tasks', help='Optional comma-separated fixed subset of tasks')
    p.add_argument('--paired-initial-states', action='store_true',
                   help='Fresh, deterministically seeded simulator reset with initial-state fingerprints')
    p.add_argument('--state-project', type=Path, help='Enable State2 chunk scheduling')
    p.add_argument('--calibration-path', type=Path,
                   help='Load a saved State2 calibration instead of the uncalibrated v_ref=1 default')
    p.add_argument('--coarse-chunk', type=int, default=20)
    p.add_argument('--fine-chunk-max', type=int, default=10)
    p.add_argument('--minimum-prefix', type=int, default=5)
    p.add_argument('--enter-ratio', type=float, default=0.75)
    p.add_argument('--exit-ratio', type=float, default=1.20)
    p.add_argument('--enter-confirm', type=int, default=4)
    p.add_argument('--exit-confirm', type=int, default=5)
    p.add_argument('--adaptive-quantum', type=int, default=5)
    p.add_argument('--horizon-smoothing', type=float, default=1.0)
    p.add_argument('--max-horizon-change', type=int, default=10)
    p.add_argument('--warmup-queries', type=int, default=0)
    args = p.parse_args()
    if args.episodes < 1:
        raise ValueError('episodes must be positive')
    if args.calibration_path is not None and args.state_project is None:
        raise ValueError('--calibration-path requires --state-project')
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output/'episodes.jsonl').exists():
        raise FileExistsError('Existing episode results preserved; use a fresh output')
    scheduler_config = calibration = decoder = None
    if args.state_project is not None:
        source = args.state_project.expanduser().resolve()/'src'
        if not (source/'state_chunk'/'__init__.py').is_file():
            raise FileNotFoundError(f'State2 source not found: {source}')
        sys.path.insert(0, str(source))
        from state_chunk import Calibration, CartesianDecoder, Scheduler, SchedulerConfig
        scheduler_config = SchedulerConfig(
            native_horizon=args.coarse_chunk,
            h_min=args.minimum_prefix,
            fine_horizon_max=args.fine_chunk_max,
            adaptive_horizon_high=args.coarse_chunk,
            adaptive_horizon_quantum=args.adaptive_quantum,
            horizon_smoothing=args.horizon_smoothing,
            max_horizon_change=args.max_horizon_change,
            enter_ratio=args.enter_ratio,
            exit_ratio=args.exit_ratio,
            enter_confirm=args.enter_confirm,
            exit_confirm=args.exit_confirm,
            warmup_queries=args.warmup_queries,
        )
        decoder = CartesianDecoder('delta', dt=1.0)
        calibration = (Calibration.load(args.calibration_path) if args.calibration_path is not None
                       else Calibration(
                           v_ref=1.0,
                           decoder_signature=decoder.signature(),
                           source='MetaWorld clipped XYZ action magnitude; denominator floor only',
                       ))
        if calibration.decoder_signature != decoder.signature():
            raise ValueError('Calibration decoder signature does not match MetaWorld actions')
        if (calibration.alpha_fast != scheduler_config.alpha_fast or
                calibration.alpha_slow != scheduler_config.alpha_slow):
            raise ValueError('Calibration EWMA coefficients do not match scheduler')
    OmegaConf.register_new_resolver('eval', eval, replace=True)
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    config = json.loads(ENV_CONFIG.read_text())
    descriptions = json.loads((args.checkpoint.parent.parent/'task_descriptions.json').read_text())
    task_mapping = []
    for index in range(50):
        # Dataset push-back prompt differs from the existing LeRobot prompt.
        candidates = [name for name, prompt in config['TASK_DESCRIPTIONS'].items()
                      if prompt == descriptions[str(index)]]
        if index == 40:
            candidates = ['push-v3']
        elif index == 49:
            candidates = ['push-back-v3']
        if len(candidates) != 1:
            raise ValueError(f'Ambiguous dataset task{index}: {candidates}')
        name = candidates[0]
        groups = [g for g, names in config['DIFFICULTY_TO_TASKS'].items() if name in names]
        assert len(groups) == 1
        task_mapping.append({'task': name, 'dataset_task_id': index, 'difficulty': groups[0]})
    assert len({t['task'] for t in task_mapping}) == 50
    if args.task:
        task_mapping = [t for t in task_mapping if t['task'] == args.task]
        if not task_mapping:
            raise ValueError(args.task)
    if args.tasks:
        names = set(args.tasks.split(','))
        task_mapping = [t for t in task_mapping if t['task'] in names]
        if {t['task'] for t in task_mapping} != names:
            raise ValueError('Unknown requested tasks')
    print(f'Loading {args.checkpoint}', flush=True)
    payload = torch.load(args.checkpoint, map_location='cpu', pickle_module=dill)
    cfg = payload['cfg']
    policy = hydra.utils.instantiate(cfg.policy)
    state_key = 'ema_model' if cfg.training.use_ema else 'model'
    policy.load_state_dict(payload['state_dicts'][state_key], strict=True)
    del payload
    gc.collect()
    policy.to('cuda').eval()
    assert policy.horizon == 24 and policy.n_obs_steps == 2 and policy.n_action_steps == 20
    assert policy.num_inference_steps == 100
    if scheduler_config is not None and scheduler_config.native_horizon != policy.n_action_steps:
        raise ValueError('State2 coarse chunk must match the checkpoint action steps')
    manifest = {'checkpoint': str(args.checkpoint.resolve()), 'state_key': state_key,
                'gpu': os.environ.get('CUDA_VISIBLE_DEVICES'), 'seed': args.seed,
                'episodes_per_task': args.episodes, 'expected_episodes': len(task_mapping)*args.episodes,
                'horizon': 24, 'n_obs_steps': 2, 'execute_actions': 20, 'denoising_steps': 100,
                'alignment': 'obs[t-1,t]; action_pred[:,1:21] starts at action[t]',
                'task_mapping': task_mapping, 'difficulty_groups': list(config['DIFFICULTY_TO_TASKS']),
                'camera': 'corner2 position [0.75,0.075,0.7]; renderer flip axes0,1 as LeRobot adapter',
                'image': '480px renderer -> PIL bilinear128 RGB, /255; checkpoint eval crop',
                'state': 'raw_obs[:4]', 'action': 'clip [-1,1]; no extra scaling or delay',
                'termination': 'first success or environment termination/truncation or max_path_length',
                'reset': 'MT1(seed42), train_tasks[0], freeze_rand_vec=False; reset seed1000+episode',
                'success_rate_unit': 'fraction [0,1]', 'started_at': time.strftime('%Y-%m-%d %H:%M:%S')}
    if args.paired_initial_states:
        manifest['reset'] = 'fresh MT1(seed42) simulator per episode; task-specific global/environment RNG seed; state fingerprint'
        manifest['paired_initial_states'] = True
    if scheduler_config is not None:
        manifest['strategy'] = 'state2'
        manifest['scheduler_config'] = asdict(scheduler_config)
        manifest['calibration'] = asdict(calibration)
        if args.calibration_path is not None:
            manifest['calibration_path'] = str(args.calibration_path.resolve())
        manifest['speed_definition'] = 'norm(clip(action[:3], -1, 1)); action-space proxy, not physical velocity'
        manifest['fine_horizon_cap_enforced'] = True
    write_json(args.output/'manifest.json', manifest)
    left, right = socket.socketpair()
    left.settimeout(600)
    env = os.environ.copy()
    env.pop('PYTHONPATH', None)
    process = subprocess.Popen([SIM_PYTHON, str(ROOT/'metaworld_eval_server.py'), '--fd', str(right.fileno())],
                               pass_fds=(right.fileno(),), env=env)
    right.close()

    def request(value):
        send(left, value)
        response = receive(left)
        if 'error' in response:
            raise RuntimeError(response['error'])
        return response

    records = []
    try:
        ready = receive(left)
        if not ready.get('ready'):
            raise RuntimeError(ready)
        print(f'Loaded {state_key}; simulator ready; {manifest["expected_episodes"]} episodes', flush=True)
        for task in task_mapping:
            for episode in range(args.episodes):
                started = time.monotonic()
                seed = args.seed+episode
                torch.manual_seed(seed + task['dataset_task_id']*10000)
                reset = request({'op': 'reset', 'task': task['task'], 'seed': seed,
                                 'paired_initial_states': args.paired_initial_states})
                first = reset['observations'][0]
                if episode == 0:
                    audit = args.output/'initial_observations'
                    audit.mkdir(exist_ok=True)
                    Image.fromarray(first['image']).save(audit/(task['task']+'.png'))
                history = collections.deque([first, first], maxlen=2)
                steps = 0
                success = False
                reward_sum = 0.0
                plans = 0
                policy.reset()
                scheduler = None
                chunk_decisions = []
                if scheduler_config is not None:
                    scheduler = Scheduler(calibration, decoder=decoder, config=scheduler_config)
                    scheduler.reset()
                while steps < reset['max_steps']:
                    images = np.stack([o['image'].transpose(2,0,1) for o in history]).astype(np.float32)/255.0
                    states = np.stack([o['state'] for o in history])
                    one_hot = np.zeros((2,50), dtype=np.float32)
                    one_hot[:,task['dataset_task_id']] = 1
                    obs = {k:torch.from_numpy(v[None]).to('cuda') for k,v in
                           {'image':images, 'state':states, 'task_id':one_hot}.items()}
                    with torch.no_grad():
                        prediction = policy.predict_action(obs)
                    actions = prediction['action']
                    assert actions.shape == (1,20,4)
                    assert torch.equal(actions, prediction['action_pred'][:,1:21])
                    if not torch.isfinite(actions).all():
                        raise ValueError(f'Nonfinite policy actions: {task}, episode{episode}')
                    actions = actions[0].cpu().numpy()
                    decision = None
                    if scheduler is not None:
                        # The simulator clips to [-1,1] before executing; State2
                        # must compute both predicted and committed speeds on
                        # precisely those executed action values.
                        clipped = np.clip(actions, -1, 1)
                        mode_before = scheduler.state.mode
                        # State2's continuous horizon interpolation does not
                        # itself cap the fine mode. Limit the predictive window
                        # here so fine-mode execution never exceeds its maximum.
                        candidate = clipped[:args.fine_chunk_max] if mode_before == 'fine' else clipped
                        decision = scheduler.select_horizon(candidate)
                        selected = min(decision.horizon, reset['max_steps']-steps)
                        if mode_before == 'fine' and selected > args.fine_chunk_max:
                            raise RuntimeError('Fine-mode action chunk exceeds its configured maximum')
                    else:
                        selected = min(20, reset['max_steps']-steps)
                    actions = actions[:selected]
                    result = request({'op':'step', 'actions':actions})
                    if scheduler is not None:
                        executed = int(result['steps'])
                        executed_actions = clipped[:executed]
                        scheduler.commit(executed_actions, decision)
                        if scheduler.has_pending_decision:
                            scheduler.discard(decision)
                        chunk_decisions.append({
                            'start_step': steps,
                            'selected': selected,
                            'executed': executed,
                            'ratio': decision.ratio_at_query,
                            'event': decision.event,
                            'reason': decision.replan_reason,
                            'mode_before': mode_before,
                            'mode_after': scheduler.state.mode,
                            'speeds': np.linalg.norm(executed_actions[:, :3], axis=1).tolist(),
                        })
                    steps += result['steps']
                    reward_sum += result['reward_sum']
                    plans += 1
                    history.extend(result['observations'])
                    success = success or result['success']
                    if result['done']:
                        break
                row = {**task, 'episode':episode, 'seed':seed, 'success':bool(success), 'steps':steps,
                       'plans':plans, 'reward_sum':reward_sum, 'seconds':time.monotonic()-started}
                if args.paired_initial_states:
                    row['initial_state_sha256'] = reset['initial_state_sha256']
                if scheduler is not None:
                    row['chunk_decisions'] = chunk_decisions
                with (args.output/'episodes.jsonl').open('a') as f:
                    f.write(json.dumps(row)+'\n')
                    f.flush()
                records.append(row)
                summarize(args.output, records, manifest)
                print(f'[{len(records)}/{manifest["expected_episodes"]}] {task["task"]} '
                      f'episode={episode} success={success} steps={steps} seconds={row["seconds"]:.1f}', flush=True)
        print('EVALUATION COMPLETE', flush=True)
    finally:
        try:
            send(left, {'op':'close'})
        except (OSError, EOFError):
            pass
        left.close()
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            process.terminate()
            process.wait(timeout=10)


if __name__ == '__main__':
    main()
