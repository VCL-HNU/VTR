#!/usr/bin/env python3
"""Run adaptive action chunking with the local LeRobot PI0 LIBERO checkpoint."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time
from zoneinfo import ZoneInfo

os.environ.setdefault("MUJOCO_GL", "glx")
os.environ.setdefault("PYOPENGL_PLATFORM", "glx")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np

from aac_pi0 import select_chunk

ROOT = Path(__file__).resolve().parent
PI0_ROOT = ROOT.parent / "Π0"
_POLICY_CACHE = {}
sys.path.insert(0, str(PI0_ROOT))
from run_libero_state_chunk import SUITE_MAX_STEPS, policy_observation, write_json_atomic  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=tuple(SUITE_MAX_STEPS), default="libero_spatial")
    parser.add_argument("--task-id", type=int, default=0)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", default="cuda", help="Torch device, e.g. cuda or cuda:1")
    parser.add_argument("--checkpoint", type=Path, default=PI0_ROOT / "checkpoints/pi0_libero_finetuned_v044")
    parser.add_argument("--tokenizer-model", type=Path, default=PI0_ROOT / "tokenizer/paligemma/tokenizer.model")
    parser.add_argument("--output-dir", type=Path, default=None, help="Defaults to a new timestamped run directory")
    parser.add_argument("--num-samples", type=int, default=8)
    parser.add_argument("--sample-batch-size", type=int, default=2, help="Smaller batches use less GPU memory")
    parser.add_argument("--max-horizon", type=int, default=16)
    parser.add_argument("--min-horizon", type=int, default=2)
    parser.add_argument("--move-threshold", type=float, default=0.2, help="LIBERO action units; <=0 disables motion floor")
    parser.add_argument("--sample-selector", choices=("first", "medoid"), default="first")
    parser.add_argument("--cycle-init-states", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Continue completed episodes from summary.json")
    return parser.parse_args()


def sample_chunks(policy, preprocessor, postprocessor, observation: dict, num_samples: int, batch_size: int):
    """Sample multiple diffusion trajectories for one observation and one model load."""
    import torch

    batch = preprocessor(observation)
    tensor_fields = {key: value for key, value in batch.items() if torch.is_tensor(value)}
    if not tensor_fields or any(value.shape[0] != 1 for value in tensor_fields.values()):
        raise ValueError("PI0 preprocessor did not produce tensor fields with leading dimension 1")
    normalized_parts = []
    action_parts = []
    with torch.inference_mode():
        for start in range(0, num_samples, batch_size):
            count = min(batch_size, num_samples - start)
            repeated = {
                key: value.expand(count, *value.shape[1:]) if torch.is_tensor(value)
                else value * count if isinstance(value, list) and len(value) == 1
                else value
                for key, value in batch.items()
            }
            normalized = policy.predict_action_chunk(repeated)
            actions = postprocessor(normalized)
            normalized_parts.append(normalized.detach().cpu().numpy())
            action_parts.append(actions.detach().cpu().numpy())
    return np.concatenate(normalized_parts), np.concatenate(action_parts)


def main() -> None:
    args = parse_args()
    if args.episodes < 1 or args.num_samples < 2 or args.sample_batch_size < 1:
        raise ValueError("episodes must be >=1, num_samples >=2, and sample_batch_size >=1")
    if not 2 <= args.min_horizon <= args.max_horizon <= 50:
        raise ValueError("Expected 2 <= min_horizon <= max_horizon <= 50")
    max_steps = args.max_steps or SUITE_MAX_STEPS[args.suite]
    if max_steps < 1:
        raise ValueError("max_steps must be positive")
    checkpoint = args.checkpoint.expanduser().resolve()
    tokenizer_path = args.tokenizer_model.expanduser().resolve()
    if not (checkpoint / "model.safetensors").is_file():
        raise FileNotFoundError(f"PI0 checkpoint missing model.safetensors: {checkpoint}")
    if not tokenizer_path.is_file():
        raise FileNotFoundError(f"PaliGemma tokenizer missing: {tokenizer_path}")
    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir is not None
        else ROOT / "results" / f"{args.suite}_task_{args.task_id:02d}_{datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S_%f')}"
    )
    if not args.resume and ((output_dir / "run_config.json").exists() or (output_dir / "summary.json").exists() or any(output_dir.glob("episode_*.jsonl"))):
        raise FileExistsError(f"AAC results already exist in {output_dir}; choose a new --output-dir")

    import torch
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.pi0 import PI0Policy
    from transformers import GemmaTokenizer
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    suite = benchmark.get_benchmark_dict()[args.suite]()
    if not 0 <= args.task_id < suite.n_tasks:
        raise ValueError(f"task-id must be in [0, {suite.n_tasks - 1}]")
    task = suite.get_task(args.task_id)
    initial_states = torch.load(
        Path(get_libero_path("init_states")) / task.problem_folder / task.init_states_file,
        weights_only=False,
    )
    if args.episodes > len(initial_states) and not args.cycle_init_states:
        raise ValueError(f"Only {len(initial_states)} initial states are available; pass --cycle-init-states")

    config = PreTrainedConfig.from_pretrained(checkpoint)
    config.device = args.device
    config.compile_model = False
    config.gradient_checkpointing = False
    tokenizer = GemmaTokenizer(vocab_file=str(tokenizer_path))
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=config,
        pretrained_path=checkpoint,
        dataset_stats=None,
        preprocessor_overrides={
            "tokenizer_processor": {"tokenizer": tokenizer},
            "device_processor": {"device": args.device},
        },
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    run_config = {
        "checkpoint": str(checkpoint), "suite": args.suite, "task_id": args.task_id,
        "task": task.language, "episodes": args.episodes, "max_steps": max_steps,
        "seed": args.seed, "num_samples": args.num_samples,
        "sample_batch_size": args.sample_batch_size, "max_horizon": args.max_horizon,
        "min_horizon": args.min_horizon, "move_threshold": args.move_threshold,
        "sample_selector": args.sample_selector, "device": args.device,
    }
    config_path = output_dir / "run_config.json"
    summary_path = output_dir / "summary.json"
    results = []
    if args.resume and summary_path.exists():
        saved = json.loads(summary_path.read_text())
        results = saved.get("episode_results", [])
        if not isinstance(results, list) or [r.get("episode") for r in results] != list(range(len(results))):
            raise ValueError(f"Invalid AAC resume summary: {summary_path}")
        if len(results) > args.episodes:
            raise ValueError(f"Resume summary has more than {args.episodes} episodes: {summary_path}")
    if args.resume and config_path.exists():
        existing_config = json.loads(config_path.read_text())
        changed = {key for key in run_config if existing_config.get(key) != run_config[key]}
        if set(existing_config) != set(run_config) or changed - {"sample_batch_size"}:
            raise ValueError(f"Existing AAC run configuration differs: {config_path}")
        if changed and len(results) < args.episodes:
            old_batch_size = existing_config["sample_batch_size"]
            for item in results:
                item.setdefault("sample_batch_size", old_batch_size)
            history_path = output_dir / "batch_size_transitions.json"
            transitions = json.loads(history_path.read_text()) if history_path.exists() else []
            transitions.append({
                "from": old_batch_size, "to": args.sample_batch_size,
                "completed_episodes": len(results),
                "changed_at_utc": datetime.now(timezone.utc).isoformat(),
            })
            write_json_atomic(history_path, transitions)
            if results:
                write_json_atomic(summary_path, {
                    **run_config, "completed_episodes": len(results),
                    "successes": sum(item["success"] for item in results),
                    "success_rate": sum(item["success"] for item in results) / len(results),
                    "episode_results": results,
                })
            write_json_atomic(config_path, run_config)
            print(f"[resume] batch size {old_batch_size} -> {args.sample_batch_size} after {len(results)} episodes", flush=True)
    else:
        write_json_atomic(config_path, run_config)
    if len(results) == args.episodes:
        print(f"[resume] already complete: {summary_path}", flush=True)
        return

    cache_key = (str(checkpoint), args.device)
    policy = _POLICY_CACHE.get(cache_key)
    if policy is None:
        print(f"[model] loading {checkpoint} on {args.device}", flush=True)
        policy = PI0Policy.from_pretrained(checkpoint, config=config).eval()
        _POLICY_CACHE[cache_key] = policy
        print("[model] loaded and retained for subsequent tasks", flush=True)
    else:
        print(f"[model] reusing loaded policy on {args.device}", flush=True)

    env = OffScreenRenderEnv(
        bddl_file_name=str(Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file),
        camera_heights=256,
        camera_widths=256,
    )
    env.seed(args.seed)
    try:
        for episode in range(len(results), args.episodes):
            torch.manual_seed(args.seed + episode)
            if args.device.startswith("cuda"):
                torch.cuda.manual_seed_all(args.seed + episode)
            policy.reset()
            env.reset()
            observation = env.set_init_state(initial_states[episode % len(initial_states)])
            for _ in range(10):
                observation, _, _, _ = env.step([0.0] * 6 + [-1.0])

            steps = 0
            success = False
            inference_seconds = 0.0
            episode_started = time.monotonic()
            chunk_lengths = []
            trace_path = output_dir / f"episode_{episode:03d}.jsonl"
            with trace_path.open("w", encoding="utf-8") as trace:
                while steps < max_steps and not success:
                    started = time.monotonic()
                    normalized, actions = sample_chunks(
                        policy, preprocessor, postprocessor,
                        policy_observation(observation, task.language),
                        args.num_samples, args.sample_batch_size,
                    )
                    inference_seconds += time.monotonic() - started
                    decision = select_chunk(
                        normalized, actions,
                        max_horizon=args.max_horizon,
                        min_horizon=args.min_horizon,
                        move_threshold=args.move_threshold,
                        sample_selector=args.sample_selector,
                    )
                    committed = 0
                    for action in actions[decision.sample_id, :decision.horizon]:
                        if steps >= max_steps:
                            break
                        observation, _, done, _ = env.step(action.tolist())
                        steps += 1
                        committed += 1
                        success = bool(done)
                        if success:
                            break
                    chunk_lengths.append(committed)
                    record = {
                        "step": steps, "chosen_horizon": decision.horizon,
                        "executed_horizon": committed, "sample_id": decision.sample_id,
                        "entropy_horizon": decision.entropy_horizon,
                        "motion_horizon": decision.motion_horizon,
                        "entropy": decision.entropy.tolist(),
                        "chunk_mean_entropy": decision.chunk_mean.tolist(),
                        "motion": decision.motion.tolist(), "success": success,
                    }
                    trace.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                    print(
                        f"[episode {episode + 1}/{args.episodes}] step={steps}/{max_steps} "
                        f"chunk={committed} entropy={decision.entropy_horizon} "
                        f"motion={decision.motion_horizon} sample={decision.sample_id} success={success}",
                        flush=True,
                    )
            results.append({
                "episode": episode, "success": success, "steps": steps,
                "sample_batch_size": args.sample_batch_size,
                "chunks": len(chunk_lengths), "chunk_lengths": chunk_lengths,
                "inference_seconds": inference_seconds,
                "elapsed_seconds": time.monotonic() - episode_started,
                "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            })
            write_json_atomic(output_dir / "summary.json", {
                **run_config, "completed_episodes": len(results),
                "successes": sum(item["success"] for item in results),
                "success_rate": sum(item["success"] for item in results) / len(results),
                "episode_results": results,
            })
    finally:
        env.close()
    print(f"complete: success={sum(item['success'] for item in results)}/{len(results)} results={output_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
