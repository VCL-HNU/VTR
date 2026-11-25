#!/usr/bin/env python3
"""Evaluate the 40-task Diffusion Policy with the state chunk scheduler."""

import argparse
import collections
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

from eval_libero_multitask import (
    DUMMY_ACTION,
    MAX_STEPS,
    SUITES,
    SUITE_OFFSETS,
    checkpoint_rotates_images,
    load_policy,
    make_obs,
    read_records,
    write_summary,
)


def load_state_chunk(state_project):
    source = Path(state_project).expanduser().resolve() / "src"
    if not (source / "state_chunk" / "__init__.py").is_file():
        raise FileNotFoundError(f"state-action-chunk source not found: {source}")
    sys.path.insert(0, str(source))
    from state_chunk import Calibration, CartesianDecoder, Scheduler, SchedulerConfig
    try:
        from state_chunk.diagnostics import JsonlLogger, plot_trace
    except ModuleNotFoundError:
        JsonlLogger = plot_trace = None

    return Calibration, CartesianDecoder, Scheduler, SchedulerConfig, JsonlLogger, plot_trace


def load_calibrations(root, calibration_type):
    root = Path(root).expanduser().resolve()
    manifest = json.loads((root / "manifest.json").read_text())
    result = {}
    for item in manifest["tasks"]:
        path = Path(item["calibration_path"])
        if not path.is_absolute():
            path = root / path
        result[item["task"]] = calibration_type.load(path)
    if len(result) != 40:
        raise ValueError(f"Expected 40 task calibrations, found {len(result)}")
    return result


def write_run_config(path, value):
    if path.exists():
        existing = json.loads(path.read_text())
        if existing != value:
            raise ValueError(f"Existing output has a different configuration: {path}")
        return
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--state-project",
        default="/mnt/disk/TaoKeyu/state/state",
        help="State scheduler project containing src/state_chunk",
    )
    parser.add_argument(
        "--calibration-root",
        default="/mnt/disk/TaoKeyu/state/state/cache/libero_calibration",
    )
    parser.add_argument("--suites", nargs="+", choices=SUITES, default=list(SUITES))
    parser.add_argument("--task-ids", nargs="+", type=int, default=list(range(10)))
    parser.add_argument("--trials", type=int, default=50)
    parser.add_argument(
        "--trial-ids", nargs="+", type=int, default=None,
        help="Evaluate only these trial IDs; by default evaluate 0 through trials-1.",
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--num-steps-wait", type=int, default=10)
    parser.add_argument("--coarse-chunk", type=int, default=16)
    parser.add_argument("--fine-chunk-min", type=int, default=3)
    parser.add_argument("--fine-chunk-max", type=int, default=8)
    parser.add_argument("--minimum-prefix", type=int, default=2)
    parser.add_argument("--enter-confirm", type=int, default=2)
    parser.add_argument("--exit-confirm", type=int, default=2)
    parser.add_argument("--enter-ratio", type=float, default=0.75)
    parser.add_argument("--exit-ratio", type=float, default=1.20)
    parser.add_argument("--adaptive-quantum", type=int, default=2)
    parser.add_argument("--horizon-smoothing", type=float, default=1.0)
    parser.add_argument("--max-horizon-change", type=int, default=4)
    parser.add_argument("--warmup-queries", type=int, default=2)
    parser.add_argument(
        "--trace-dir",
        default=None,
        help="Optionally save per-step scheduler traces and speed plots here.",
    )
    parser.add_argument(
        "--action-offset",
        type=int,
        default=0,
        help="Discard this many leading predicted actions before scheduling and execution.",
    )
    args = parser.parse_args()
    trial_ids = args.trial_ids if args.trial_ids is not None else list(range(args.trials))
    if not trial_ids or len(set(trial_ids)) != len(trial_ids):
        raise ValueError("trial-ids must be nonempty and unique")
    if any(trial < 0 or trial >= args.trials for trial in trial_ids):
        raise ValueError("Each trial-id must satisfy 0 <= trial-id < trials")

    (
        Calibration,
        CartesianDecoder,
        Scheduler,
        SchedulerConfig,
        JsonlLogger,
        plot_trace,
    ) = load_state_chunk(args.state_project)
    if args.trace_dir is not None and JsonlLogger is None:
        raise ValueError(f"Selected State project has no diagnostics module: {args.state_project}")

    if args.action_offset < 0:
        raise ValueError("action-offset must be nonnegative")

    scheduler_kwargs = dict(
        native_horizon=args.coarse_chunk,
        h_min=args.minimum_prefix,
        fine_horizon_max=args.fine_chunk_max,
        alpha_fast=0.50,
        alpha_slow=0.12,
        enter_ratio=args.enter_ratio,
        enter_confirm=args.enter_confirm,
        exit_ratio=args.exit_ratio,
        exit_confirm=args.exit_confirm,
        epsilon_fraction=0.05,
        warmup_queries=args.warmup_queries,
    )
    if "adaptive_horizon_low" in SchedulerConfig.__dataclass_fields__:
        scheduler_kwargs.update(
            adaptive_horizon_high=args.coarse_chunk,
            adaptive_horizon_quantum=args.adaptive_quantum,
            horizon_smoothing=args.horizon_smoothing,
            max_horizon_change=args.max_horizon_change,
        )
    else:
        scheduler_kwargs["fine_horizon_min"] = args.fine_chunk_min
    scheduler_config = SchedulerConfig(**scheduler_kwargs)
    is_state2 = "adaptive_horizon_low" in SchedulerConfig.__dataclass_fields__
    output = Path(args.output).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    records_path = output / "episodes.jsonl"
    summary_path = output / "summary.json"
    run_config = {
        "checkpoint": str(Path(args.checkpoint).expanduser().resolve()),
        "state_project": str(Path(args.state_project).expanduser().resolve()),
        "execution_strategy": (
            "adaptive_state2_chunk" if is_state2 else "dynamic_state_chunk"
        ),
        "scheduler_config": asdict(scheduler_config),
        "suites": args.suites,
        "task_ids": args.task_ids,
        "trials": args.trials,
        "seed": args.seed,
        "action_offset": args.action_offset,
    }
    if args.trial_ids is not None:
        run_config["trial_ids"] = trial_ids
    write_run_config(output / "run_config.json", run_config)

    records = read_records(records_path)
    completed = {(row["suite"], row["task_id"], row["trial"]) for row in records}
    calibrations = load_calibrations(args.calibration_root, Calibration)
    policy, cfg = load_policy(args.checkpoint, args.device)
    rotate_images = checkpoint_rotates_images(cfg)
    available_horizon = policy.horizon - args.action_offset
    if available_horizon < scheduler_config.native_horizon:
        raise ValueError(
            f"Policy predicts {policy.horizon} actions; after offset {args.action_offset}, "
            f"only {available_horizon} actions remain, fewer than the required "
            f"{scheduler_config.native_horizon}"
        )
    if "task_id" not in cfg.shape_meta.obs:
        raise ValueError("Checkpoint is not the 40-task conditioned policy")

    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    total_requested = len(args.suites) * len(args.task_ids) * len(trial_ids)
    if is_state2:
        strategy_description = (
            f"state2 chunks low={args.fine_chunk_max}, high={args.coarse_chunk}, "
            f"h_min={args.minimum_prefix}, quantum={args.adaptive_quantum}"
        )
        chunk_description = {
            "strategy": "state2",
            "horizon_low": args.fine_chunk_max,
            "horizon_high": args.coarse_chunk,
            "minimum_prefix": args.minimum_prefix,
            "quantum": args.adaptive_quantum,
            "horizon_smoothing": args.horizon_smoothing,
            "max_horizon_change": args.max_horizon_change,
            "action_offset": args.action_offset,
        }
    else:
        strategy_description = (
            f"state chunks coarse={args.coarse_chunk}, "
            f"fine={args.fine_chunk_min}-{args.fine_chunk_max}, "
            f"h_min={args.minimum_prefix}"
        )
        chunk_description = {
            "coarse_max": args.coarse_chunk,
            "fine_min": args.fine_chunk_min,
            "fine_max": args.fine_chunk_max,
            "minimum_prefix": args.minimum_prefix,
            "action_offset": args.action_offset,
        }
    print(
        f"Evaluating {total_requested} episodes with {strategy_description}, "
        f"action_offset={args.action_offset}; already completed={len(completed)}",
        flush=True,
    )

    with records_path.open("a", buffering=1) as record_stream:
        for suite_name in args.suites:
            suite = benchmark.get_benchmark_dict()[suite_name]()
            for task_id in args.task_ids:
                if not 0 <= task_id < suite.n_tasks:
                    raise ValueError(f"Invalid task {task_id} for {suite_name}")
                task_index = SUITE_OFFSETS[suite_name] + task_id
                task = suite.get_task(task_id)
                calibration = calibrations.get(task.language)
                if calibration is None:
                    raise ValueError(f"No state calibration for task: {task.language}")
                initial_states = suite.get_task_init_states(task_id)
                bddl_path = os.path.join(
                    get_libero_path("bddl_files"), task.problem_folder, task.bddl_file
                )
                env = OffScreenRenderEnv(
                    bddl_file_name=bddl_path,
                    camera_heights=args.image_size,
                    camera_widths=args.image_size,
                    render_gpu_device_id=-1,
                )
                env.seed(args.seed + task_index)
                try:
                    for trial in trial_ids:
                        key = (suite_name, task_id, trial)
                        if key in completed:
                            continue
                        started = time.monotonic()
                        env.reset()
                        obs = env.set_init_state(initial_states[trial % len(initial_states)])
                        policy.reset()
                        trace_logger = None
                        trace_path = None
                        trace_plot_path = None
                        if args.trace_dir is not None:
                            trace_root = Path(args.trace_dir).expanduser().resolve()
                            trace_root.mkdir(parents=True, exist_ok=True)
                            trace_stem = f"{suite_name}_task{task_id:02d}_trial{trial:02d}"
                            trace_path = trace_root / f"{trace_stem}.jsonl"
                            trace_plot_path = trace_root / f"{trace_stem}_speed.png"
                            trace_path.unlink(missing_ok=True)
                            trace_logger = JsonlLogger(trace_path)
                        scheduler = Scheduler(
                            calibration,
                            decoder=CartesianDecoder("delta", dt=1.0),
                            config=scheduler_config,
                            logger=trace_logger,
                        )
                        if trace_logger is not None:
                            trace_logger.metadata(scheduler)
                        history = collections.deque(maxlen=policy.n_obs_steps)
                        success = False

                        for _ in range(args.num_steps_wait):
                            obs, _, done, _ = env.step(DUMMY_ACTION)
                            if done or env.check_success():
                                success = True
                                break
                        if not success:
                            first = make_obs(obs, task_index, rotate_images=rotate_images)
                            for _ in range(policy.n_obs_steps):
                                history.append(first)

                        steps = 0
                        replans = 0
                        selected_chunks = []
                        executed_chunks = []
                        max_steps = MAX_STEPS[suite_name]
                        while not success and steps < max_steps:
                            np_obs = {
                                name: np.stack([item[name] for item in history], axis=0)[None]
                                for name in history[-1]
                            }
                            torch_obs = {
                                name: torch.from_numpy(value).to(policy.device)
                                for name, value in np_obs.items()
                            }
                            with torch.inference_mode():
                                prediction = policy.predict_action(torch_obs)
                            raw_actions = prediction["action_pred"][0].detach().cpu().numpy()
                            actions = raw_actions[
                                args.action_offset : args.action_offset + args.coarse_chunk
                            ]
                            if actions.shape != (args.coarse_chunk, 7):
                                raise RuntimeError(f"Unexpected action prediction shape {actions.shape}")

                            decision = scheduler.select_horizon(actions)
                            selected_chunks.append(decision.horizon)
                            replans += 1
                            committed = 0
                            replan_requested = False
                            try:
                                for action in actions[: decision.horizon]:
                                    obs, _, done, _ = env.step(action)
                                    replan_requested |= scheduler.commit(action[None], decision)
                                    committed += 1
                                    steps += 1
                                    history.append(
                                        make_obs(obs, task_index, rotate_images=rotate_images)
                                    )
                                    success = bool(done or env.check_success())
                                    if success or steps >= max_steps:
                                        break
                                    if replan_requested and committed >= scheduler_config.h_min:
                                        break
                            finally:
                                if scheduler.has_pending_decision:
                                    scheduler.discard(decision)
                            if committed:
                                executed_chunks.append(committed)

                        row = {
                            "suite": suite_name,
                            "task_id": task_id,
                            "task_index": task_index,
                            "trial": trial,
                            "success": int(success),
                            "steps": steps,
                            "replans": replans,
                            "action_chunk": chunk_description,
                            "selected_chunk_lengths": selected_chunks,
                            "executed_chunk_lengths": executed_chunks,
                            "final_mode": scheduler.state.mode,
                            "elapsed_seconds": time.monotonic() - started,
                        }
                        record_stream.write(json.dumps(row, sort_keys=True) + "\n")
                        if trace_logger is not None:
                            trace_logger.close()
                            plot_trace(trace_path, trace_plot_path, episode=0)
                        record_stream.flush()
                        records.append(row)
                        completed.add(key)
                        write_summary(
                            summary_path,
                            records,
                            args.checkpoint,
                            chunk_description,
                            args.action_offset,
                        )
                        print(
                            f"[{len(completed)}/{total_requested}] {suite_name} "
                            f"task={task_id} trial={trial} success={int(success)} "
                            f"steps={steps} replans={replans} mode={scheduler.state.mode} "
                            f"rate={np.mean([r['success'] for r in records]):.3f}",
                            flush=True,
                        )
                finally:
                    env.close()

    write_summary(
        summary_path,
        records,
        args.checkpoint,
        chunk_description,
        args.action_offset,
    )
    print(f"Complete. Results: {summary_path}", flush=True)


if __name__ == "__main__":
    main()
