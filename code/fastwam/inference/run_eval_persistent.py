"""Evaluate remaining LIBERO tasks while retaining one policy on GPU."""

import os
import json
import sys
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import torch

import run_eval_local  # noqa: F401; installs checkpoint compatibility adapters
from lerobot.configs import parser
from lerobot.configs.eval import EvalPipelineConfig
from lerobot.scripts import lerobot_eval


SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")


@contextmanager
def task_log(path):
    sys.stdout.flush()
    sys.stderr.flush()
    saved = [os.dup(1), os.dup(2)]
    try:
        with path.open("w") as stream:
            os.dup2(stream.fileno(), 1)
            os.dup2(stream.fileno(), 2)
            yield
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        for fd, original in zip((1, 2), saved):
            os.dup2(original, fd)
            os.close(original)


@parser.wrap()
def main(cfg: EvalPipelineConfig):
    # Small per-step image conversions regress badly with host-wide thread pools.
    torch.set_num_threads(4)
    root = Path(cfg.output_dir)
    root.mkdir(parents=True, exist_ok=True)
    runtime_config = {
        "pid": os.getpid(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "torch_num_threads": torch.get_num_threads(),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "mkl_num_threads": os.environ.get("MKL_NUM_THREADS"),
        "max_episodes_rendered": cfg.eval.max_episodes_rendered,
        "started_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    (root / "runtime_config.json").write_text(json.dumps(runtime_config, indent=2) + "\n")
    print(f"Runtime configuration: {runtime_config}", flush=True)
    run_config = {
        "n_action_steps": cfg.policy.n_action_steps,
        "action_horizon": cfg.policy.action_horizon,
        "n_episodes_per_task": cfg.eval.n_episodes,
        "seed": cfg.seed,
        "checkpoint": str(cfg.policy.pretrained_path),
        "suites": list(SUITES),
    }
    config_path = root / "run_config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != run_config:
        raise ValueError(f"Run configuration differs from {config_path}; use a new result directory")
    config_path.write_text(json.dumps(run_config, indent=2) + "\n")
    original_make_policy = lerobot_eval.make_policy
    cached_policy = None

    def status(message):
        line = f"{datetime.now().astimezone().isoformat(timespec='seconds')} {message}"
        with (root / "status.txt").open("a") as stream:
            stream.write(line + "\n")
        print(line, flush=True)

    def reuse_policy(**kwargs):
        nonlocal cached_policy
        if cached_policy is None:
            cached_policy = original_make_policy(**kwargs)
            print(f"Loaded persistent policy: pid={os.getpid()}, model_id={id(cached_policy)}", flush=True)
        else:
            cached_policy.reset()
            print(f"Reusing persistent policy: pid={os.getpid()}, model_id={id(cached_policy)}", flush=True)
        return cached_policy

    lerobot_eval.make_policy = reuse_policy
    status(f"Persistent evaluation started: pid={os.getpid()}, GPU={os.environ.get('CUDA_VISIBLE_DEVICES')}, n_action_steps={cfg.policy.n_action_steps}; policy stays on GPU between tasks")
    try:
        for suite in SUITES:
            for task_id in range(10):
                output = root / suite / f"task_{task_id}"
                if (output / "eval_info.json").exists():
                    status(f"Already complete: {output}")
                    continue
                output.mkdir(parents=True, exist_ok=True)
                cfg.output_dir = output
                cfg.env = replace(cfg.env, task=suite, task_ids=[task_id], episode_length=700 if suite == "libero_10" else 400)
                status(f"Running {suite}, task {task_id}, {cfg.eval.n_episodes} episodes; pid={os.getpid()}")
                with task_log(output / "run.log"):
                    lerobot_eval.eval_main.__wrapped__(cfg)
                status(f"Completed: {output}; pid={os.getpid()}, GPU allocated={torch.cuda.memory_allocated()}, reserved={torch.cuda.memory_reserved()}; model retained")
        status("All four LIBERO suites complete")
    except BaseException as error:
        status(f"Persistent evaluation interrupted: {type(error).__name__}: {error}")
        raise
    finally:
        lerobot_eval.make_policy = original_make_policy


if __name__ == "__main__":
    main()
