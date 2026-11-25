#!/usr/bin/env python3
"""One independent, resident PI0 model for a complete fixed-chunk MT50 run."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import time
import signal

import numpy as np
import torch
import peft.peft_model as peft_model
from lerobot.scripts import lerobot_eval as evaluation
from lerobot.envs.metaworld import DIFFICULTY_TO_TASKS, MetaworldEnv
from lerobot.policies.pi0.modeling_pi0 import PI0Policy

OUTPUT = Path(os.environ["PI0_RESIDENT_OUTPUT"])
EXECUTION_STEPS = int(os.environ["PI0_RESIDENT_STEPS"])
ORIGINAL_LOAD = peft_model.load_peft_weights
ORIGINAL_ROLLOUT = evaluation.rollout
ORIGINAL_RUN_ONE = evaluation.run_one
EPISODES = []
TASK_RESULTS = []
ORIGINAL_PREDICT = PI0Policy.predict_action_chunk
ORIGINAL_STEP = MetaworldEnv.step
ORIGINAL_MAKE_POLICY = evaluation.make_policy
QUERY_COUNT = 0


def invalid(stage, details):
    atomic_json(OUTPUT / "numerical_error.json", {"stage": stage, "details": details,
                "pid": os.getpid(), "status": "paused_with_model_resident"})
    print(f"[NUMERICAL ERROR] {stage}: {details}; pausing before further actions", flush=True)
    os.kill(os.getpid(), signal.SIGSTOP)
    raise RuntimeError("Invalid numerical state; do not resume without investigating")


def checked_make_policy(*args, **kwargs):
    if os.environ.get("PI0_MODEL_LOAD_METHOD") == "original_gpu":
        snapshot_path = OUTPUT / "loading_memory.json"
        gpu = os.environ.get("PI0_RESIDENT_GPU", "5")
        memory = {"physical_gpu": int(gpu), "method": "original GPU model and adapter loading"}
        def capture(label):
            values = subprocess.check_output([
                "nvidia-smi", f"--id={gpu}",
                "--query-gpu=memory.total,memory.used,memory.free", "--format=csv,noheader,nounits"
            ], text=True).strip().split(",")
            memory[label] = dict(zip(("total_mib", "used_mib", "free_mib"), map(int, values)))
            atomic_json(snapshot_path, memory)
        capture("before_loading")
        print("[loading] Original GPU model and adapter loading; CPU assembly disabled", flush=True)
        policy = ORIGINAL_MAKE_POLICY(*args, **kwargs)
        torch.cuda.synchronize()
        capture("after_loading")
        for name, parameter in policy.named_parameters():
            finite = torch.isfinite(parameter)
            if not finite.all().item():
                invalid("model_weights", {"parameter": name, "dtype": str(parameter.dtype),
                        "nonfinite_count": int((~finite).sum().item()), "memory": memory})
        print("[finite-check] All loaded model parameters are finite: PASS", flush=True)
        return policy
    config = kwargs["cfg"]
    requested_device = config.device
    saved_loader = peft_model.load_peft_weights
    config.device = "cpu"
    peft_model.load_peft_weights = cpu_load_adapter
    print("[loading] Assemble and validate complete model on CPU before CUDA transfer", flush=True)
    try:
        policy = ORIGINAL_MAKE_POLICY(*args, **kwargs)
        for name, parameter in policy.named_parameters():
            if not torch.isfinite(parameter).all().item():
                invalid("cpu_model_weights", name)
        print("[finite-check] Complete CPU model parameters: PASS", flush=True)
    finally:
        config.device = requested_device
        peft_model.load_peft_weights = saved_loader
    policy.to(requested_device)
    torch.cuda.synchronize()
    for name, parameter in policy.named_parameters():
        if not torch.isfinite(parameter).all().item():
            invalid("model_weights", name)
    print("[finite-check] All loaded model parameters are finite: PASS", flush=True)
    return policy


def checked_predict(self, batch, *args, **kwargs):
    global QUERY_COUNT
    for key, value in batch.items():
        if isinstance(value, torch.Tensor) and value.is_floating_point():
            if not torch.isfinite(value).all().item():
                invalid("policy_input", {"key": key, "query": QUERY_COUNT})
    chunk = ORIGINAL_PREDICT(self, batch, *args, **kwargs)
    QUERY_COUNT += 1
    if QUERY_COUNT == 1 or not torch.isfinite(chunk).all().item():
        np.savez_compressed(OUTPUT / f"normalized_chunk_query{QUERY_COUNT}.npz",
                            actions=chunk.detach().float().cpu().numpy())
    if not torch.isfinite(chunk).all().item():
        invalid("normalized_model_output", {"query": QUERY_COUNT})
    if QUERY_COUNT == 1:
        print(f"[finite-check] First predicted chunk: PASS, min={chunk.min().item():.5g}, "
              f"max={chunk.max().item():.5g}", flush=True)
    return chunk


def checked_step(self, action):
    if not np.isfinite(action).all():
        invalid("denormalized_env_action", {"task": self.task, "action": action.tolist()})
    observation, reward, terminated, truncated, info = ORIGINAL_STEP(self, action)
    if not np.isfinite(observation["agent_pos"]).all():
        invalid("environment_state", {"task": self.task, "action": action.tolist(),
                "agent_pos": observation["agent_pos"].tolist()})
    return observation, reward, terminated, truncated, info


def cpu_load_adapter(*args, **kwargs):
    # Identical checkpoint tensors, staged in CPU RAM and copied to the already
    # resident CUDA modules. Avoid a second ~934 MiB GPU checkpoint copy.
    kwargs["device"] = "cpu"
    print("[loading] PEFT checkpoint staged on CPU; model remains on CUDA", flush=True)
    return ORIGINAL_LOAD(*args, **kwargs)


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def rollout(*args, **kwargs):
    policy = kwargs["policy"]
    if policy.config.chunk_size != 50 or policy.config.n_action_steps != EXECUTION_STEPS:
        raise ValueError("Runtime chunk configuration differs from requested fixed execution")
    started = time.monotonic()
    task = kwargs["env"].call("task")[0]
    result = ORIGINAL_ROLLOUT(*args, **kwargs)
    row = {"task": task, "seed": kwargs["seeds"][0],
           "success": bool(result["success"].any().item()),
           "steps": int(result["done"].shape[1]),
           "elapsed_seconds": time.monotonic()-started}
    EPISODES.append(row)
    with (OUTPUT / "episodes.jsonl").open("a") as stream:
        stream.write(json.dumps(row) + "\n")
    atomic_json(OUTPUT / "progress.json", {
        "status": "running", "fixed_execution_steps": EXECUTION_STEPS,
        "episodes_complete": len(EPISODES), "episodes_total": 2000,
        "current_task": task, "current_seed": row["seed"],
        "successes": sum(r["success"] for r in EPISODES),
        "success_rate_percent": 100*sum(r["success"] for r in EPISODES)/len(EPISODES),
        "cuda_allocated_mib": torch.cuda.memory_allocated()/2**20,
        "cuda_reserved_mib": torch.cuda.memory_reserved()/2**20,
    })
    if len(EPISODES) == 1:
        atomic_json(OUTPUT / "model_ready.json", {
            "pid": os.getpid(), "first_episode_complete": True,
            "cuda_reserved_mib": torch.cuda.memory_reserved()/2**20,
            "cuda_peak_reserved_mib": torch.cuda.max_memory_reserved()/2**20,
            "model_resident_until_all_2000_episodes_finish": True,
        })
    print(f"[episode] fixed{EXECUTION_STEPS} {task} seed={row['seed']} "
          f"success={row['success']} progress={len(EPISODES)}/2000", flush=True)
    return result


def run_one(*args, **kwargs):
    group, task_id, metrics = ORIGINAL_RUN_ONE(*args, **kwargs)
    TASK_RESULTS.append({"task_group": group, "task_id": task_id, "metrics": metrics})
    entries = [row for row in TASK_RESULTS if row["task_group"] == group]
    if len(entries) == len(DIFFICULTY_TO_TASKS[group]):
        directory = OUTPUT / group
        directory.mkdir(parents=True, exist_ok=True)
        atomic_json(directory / "eval_info.json", {"per_task": entries})
    return group, task_id, metrics


if __name__ == "__main__":
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if (OUTPUT / "episodes.jsonl").exists():
        raise FileExistsError("Refusing to duplicate existing resident-run episodes")
    if os.environ.get("PI0_ADAPTER_STAGING", "cpu") == "cpu":
        peft_model.load_peft_weights = cpu_load_adapter
    else:
        print("[loading] Checked loader will assemble model before its final CUDA transfer", flush=True)
    if EXECUTION_STEPS == 50:
        evaluation.make_policy = checked_make_policy
        PI0Policy.predict_action_chunk = checked_predict
        MetaworldEnv.step = checked_step
    evaluation.rollout = rollout
    evaluation.run_one = run_one
    evaluation.main()
    if len(EPISODES) != 2000:
        raise RuntimeError(f"Expected 2000 episodes, got {len(EPISODES)}")
    progress = json.loads((OUTPUT / "progress.json").read_text())
    progress["status"] = "complete"
    atomic_json(OUTPUT / "progress.json", progress)
    print("[complete] All MT50 tasks finished; process can now release its CUDA model", flush=True)
