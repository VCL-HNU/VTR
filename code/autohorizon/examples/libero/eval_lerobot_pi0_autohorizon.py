"""Evaluate the local LeRobot Pi0 LIBERO checkpoint with original AutoHorizon attention."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("MUJOCO_GL", "glx")
os.environ.setdefault("PYOPENGL_PLATFORM", "glx")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import torch

from attention_horizon import bidir_soft_pointer

ROOT = Path(__file__).resolve().parents[2]
PI0_ROOT = ROOT.parent / "Π0"
sys.path.insert(0, str(PI0_ROOT))
from run_libero_state_chunk import SUITE_MAX_STEPS, policy_observation, write_json_atomic  # noqa: E402

SUITES = tuple(SUITE_MAX_STEPS)
CHECKPOINT = PI0_ROOT / "checkpoints/pi0_libero_finetuned_v044"
TOKENIZER = PI0_ROOT / "tokenizer/paligemma/tokenizer.model"


class ActionAttentionCapture:
    """Read action-to-action attention from one Pi0 denoising step."""

    def __init__(self, policy, action_horizon: int, denoising_step: int = 3):
        self.expert = policy.model.paligemma_with_expert.gemma_expert.model
        self.action_horizon = action_horizon
        self.denoising_step = denoising_step
        self.calls = 0
        self.matrix = None
        self.original_forward = None

    def __enter__(self):
        self.original_forward = self.expert.forward

        def capture_forward(*args, **kwargs):
            self.calls += 1
            capture = self.calls == self.denoising_step
            if capture:
                kwargs["output_attentions"] = True
            output = self.original_forward(*args, **kwargs)
            if capture:
                attentions = output.attentions
                if not attentions or any(attention is None for attention in attentions):
                    raise RuntimeError("Pi0 action expert did not return attention weights")
                stacked = torch.stack(attentions).float()
                horizon = self.action_horizon
                if stacked.shape[-2] < horizon or stacked.shape[-1] < horizon:
                    raise RuntimeError(f"Action attention has unexpected shape {tuple(stacked.shape)}")
                # Pi0 puts a state token before its action tokens. Both axes must
                # select the final action tokens, exactly as in AutoHorizon.
                self.matrix = stacked[..., -horizon:, -horizon:].mean(dim=(0, 1, 2)).detach()
            return output

        self.expert.forward = capture_forward
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.expert.forward = self.original_forward


def infer_chunk(policy, preprocessor, postprocessor, observation, prompt: str):
    batch = preprocessor(policy_observation(observation, prompt))
    with torch.inference_mode(), ActionAttentionCapture(policy, policy.config.chunk_size) as capture:
        normalized = policy.predict_action_chunk(batch)
    if capture.calls != policy.config.num_inference_steps or capture.matrix is None:
        raise RuntimeError(f"Expected {policy.config.num_inference_steps} denoising steps; saw {capture.calls}")
    if not torch.isfinite(capture.matrix).all():
        raise ValueError("Action attention contains nonfinite values")
    horizon, diagnostics = bidir_soft_pointer(capture.matrix)
    actions = postprocessor(normalized).squeeze(0).numpy()
    if actions.shape != (policy.config.chunk_size, 7) or not np.isfinite(actions).all():
        raise ValueError(f"Invalid Pi0 action chunk: {actions.shape}")
    return actions, int(horizon.item()), diagnostics


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--output", type=Path, default=ROOT / "pai0result")
    parser.add_argument("--suites", nargs="+", choices=SUITES, default=list(SUITES))
    parser.add_argument("--task-ids", nargs="+", type=int, default=list(range(10)))
    parser.add_argument("--trials", type=int, default=50)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--max-steps", type=int, default=None, help="Optional smoke-test episode limit")
    return parser.parse_args()


def summarize(records, config):
    suites = {}
    tasks = {}
    for record in records:
        suites.setdefault(record["suite"], []).append(record["success"])
        tasks.setdefault(f"{record['suite']}/task_{record['task_id']:02d}", []).append(record["success"])
    return {
        "config": config,
        "completed_episodes": len(records),
        "successes": sum(record["success"] for record in records),
        "success_rate": float(np.mean([record["success"] for record in records])) if records else 0.0,
        "suite_success_rate": {key: float(np.mean(values)) for key, values in suites.items()},
        "task_success_rate": {key: float(np.mean(values)) for key, values in tasks.items()},
    }


def main():
    args = parse_args()
    if args.trials < 1 or not args.task_ids or len(set(args.task_ids)) != len(args.task_ids):
        raise ValueError("trials must be positive and task IDs must be unique")
    if any(not 0 <= task_id < 10 for task_id in args.task_ids):
        raise ValueError("LIBERO task IDs must be in [0, 9]")
    if args.max_steps is not None and args.max_steps < 1:
        raise ValueError("max-steps must be positive")

    checkpoint = args.checkpoint.expanduser().resolve()
    if not (checkpoint / "model.safetensors").is_file() or not TOKENIZER.is_file():
        raise FileNotFoundError("Pi0 checkpoint or local PaliGemma tokenizer is missing")
    output = args.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    config = {
        "checkpoint": str(checkpoint), "method": "original_autohorizon_bidir_soft_pointer",
        "attention_denoising_step": 3, "suites": args.suites, "task_ids": args.task_ids,
        "trials": args.trials, "seed": args.seed, "max_steps": args.max_steps,
    }
    config_path = output / "run_config.json"
    if config_path.exists():
        if json.loads(config_path.read_text()) != config:
            raise ValueError(f"Existing result configuration differs: {config_path}")
    else:
        write_json_atomic(config_path, config)

    records_path = output / "episodes.jsonl"
    records = [json.loads(line) for line in records_path.read_text().splitlines()] if records_path.exists() else []
    completed = {(record["suite"], record["task_id"], record["trial"]) for record in records}
    requested = {(suite, task_id, trial) for suite in args.suites for task_id in args.task_ids for trial in range(args.trials)}
    if requested <= completed:
        print(f"All {len(requested)} episodes are complete", flush=True)
        return

    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.pi0 import PI0Policy
    from transformers import GemmaTokenizer
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    policy_config = PreTrainedConfig.from_pretrained(checkpoint)
    if policy_config.type != "pi0" or policy_config.chunk_size != 50 or policy_config.num_inference_steps < 3:
        raise ValueError("Expected a 50-action Pi0 checkpoint with at least three denoising steps")
    policy_config.device = "cuda"
    policy_config.compile_model = False
    policy_config.gradient_checkpointing = False
    tokenizer = GemmaTokenizer(vocab_file=str(TOKENIZER))
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=policy_config,
        pretrained_path=checkpoint,
        dataset_stats=None,
        preprocessor_overrides={
            "tokenizer_processor": {"tokenizer": tokenizer},
            "device_processor": {"device": "cuda"},
        },
    )
    print(f"Loading Pi0 checkpoint on GPU: {checkpoint}", flush=True)
    policy = PI0Policy.from_pretrained(checkpoint, config=policy_config).eval()

    with records_path.open("a", buffering=1) as record_stream:
        for suite_name in args.suites:
            suite = benchmark.get_benchmark_dict()[suite_name]()
            for task_id in args.task_ids:
                task = suite.get_task(task_id)
                states_path = Path(get_libero_path("init_states")) / task.problem_folder / task.init_states_file
                initial_states = torch.load(states_path, weights_only=False)
                env = OffScreenRenderEnv(
                    bddl_file_name=str(Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file),
                    camera_heights=256, camera_widths=256,
                )
                env.seed(args.seed)
                try:
                    for trial in range(args.trials):
                        key = (suite_name, task_id, trial)
                        if key in completed:
                            continue
                        if trial >= len(initial_states):
                            raise ValueError(f"Only {len(initial_states)} initial states for {suite_name}/{task_id}")
                        torch.manual_seed(args.seed + trial)
                        torch.cuda.manual_seed_all(args.seed + trial)
                        policy.reset()
                        env.reset()
                        observation = env.set_init_state(initial_states[trial])
                        for _ in range(10):
                            observation, _, _, _ = env.step([0.0] * 6 + [-1.0])

                        started = time.monotonic()
                        max_steps = args.max_steps or SUITE_MAX_STEPS[suite_name]
                        steps = 0
                        success = False
                        trace = []
                        lengths = []
                        while steps < max_steps and not success:
                            actions, horizon, diagnostics = infer_chunk(
                                policy, preprocessor, postprocessor, observation, task.language
                            )
                            committed = 0
                            for action in actions[:horizon]:
                                observation, _, done, _ = env.step(action.tolist())
                                steps += 1
                                committed += 1
                                success = bool(done)
                                if success or steps >= max_steps:
                                    break
                            lengths.append(committed)
                            trace.append({
                                "step": steps, "chosen_horizon": horizon, "executed_horizon": committed,
                                "forward_horizon": diagnostics["N_forward"],
                                "backward_horizon": diagnostics["N_backward"],
                                "join_row": diagnostics["join_row"],
                            })
                        trace_path = output / "traces" / suite_name / f"task_{task_id:02d}" / f"trial_{trial:03d}.json"
                        trace_path.parent.mkdir(parents=True, exist_ok=True)
                        write_json_atomic(trace_path, trace)
                        record = {
                            "suite": suite_name, "task_id": task_id, "trial": trial,
                            "success": int(success), "steps": steps, "replans": len(lengths),
                            "chunk_lengths": lengths, "elapsed_seconds": time.monotonic() - started,
                        }
                        record_stream.write(json.dumps(record, allow_nan=False) + "\n")
                        records.append(record)
                        completed.add(key)
                        write_json_atomic(output / "summary.json", summarize(records, config))
                        print(
                            f"[{len(completed)}/{len(requested)}] {suite_name} task={task_id} "
                            f"trial={trial} success={int(success)} steps={steps} replans={len(lengths)}",
                            flush=True,
                        )
                finally:
                    env.close()
    print(f"Complete: {output / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
