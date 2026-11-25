#!/usr/bin/env python3
"""Evaluate a task-conditioned Diffusion Policy on the 40 LIBERO tasks."""

import argparse
import collections
import gc
import json
import math
import os
import time
from pathlib import Path

import dill
import hydra
import numpy as np
import torch


SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
SUITE_OFFSETS = {suite: index * 10 for index, suite in enumerate(SUITES)}
MAX_STEPS = {
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
}
DUMMY_ACTION = np.asarray([0.0] * 6 + [-1.0], dtype=np.float32)


def quat_xyzw_to_axis_angle(quat):
    quat = np.asarray(quat, dtype=np.float32).copy()
    quat[3] = np.clip(quat[3], -1.0, 1.0)
    denominator = math.sqrt(max(0.0, 1.0 - float(quat[3] ** 2)))
    if math.isclose(denominator, 0.0, abs_tol=1e-8):
        return np.zeros(3, dtype=np.float32)
    return quat[:3] * (2.0 * math.acos(float(quat[3])) / denominator)


def make_obs(obs, task_index, n_tasks=40, rotate_images=True):
    agent = obs["agentview_image"]
    wrist = obs["robot0_eye_in_hand_image"]
    if rotate_images:
        agent = agent[::-1, ::-1]
        wrist = wrist[::-1, ::-1]
    agent = np.ascontiguousarray(agent)
    wrist = np.ascontiguousarray(wrist)
    task_one_hot = np.zeros(n_tasks, dtype=np.float32)
    task_one_hot[task_index] = 1.0
    return {
        "agentview_rgb": np.moveaxis(agent, -1, 0).astype(np.float32) / 255.0,
        "eye_in_hand_rgb": np.moveaxis(wrist, -1, 0).astype(np.float32) / 255.0,
        "ee_pos": np.asarray(obs["robot0_eef_pos"], dtype=np.float32),
        "ee_ori": quat_xyzw_to_axis_angle(obs["robot0_eef_quat"]),
        "gripper_states": np.asarray(obs["robot0_gripper_qpos"], dtype=np.float32),
        "task_id": task_one_hot,
    }


def load_policy(checkpoint, device):
    print(f"Loading checkpoint: {checkpoint}", flush=True)
    payload = torch.load(checkpoint, map_location="cpu", pickle_module=dill)
    cfg = payload["cfg"]
    policy = hydra.utils.instantiate(cfg.policy)
    state_key = "ema_model" if cfg.training.use_ema else "model"
    policy.load_state_dict(payload["state_dicts"][state_key])
    del payload
    gc.collect()
    policy.to(torch.device(device))
    policy.eval()
    print(
        f"Loaded {state_key}: horizon={policy.horizon}, "
        f"trained_action_steps={policy.n_action_steps}",
        flush=True,
    )
    return policy, cfg


def checkpoint_rotates_images(cfg):
    """Match the rollout orientation saved with the training configuration."""
    runner_cfg = cfg.get("task", {}).get("env_runner", {})
    return bool(runner_cfg.get("rotate_images", True))


def read_records(path):
    records = []
    if not path.exists():
        return records
    with path.open() as stream:
        for line in stream:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def write_summary(path, records, checkpoint, action_chunk, action_offset=0):
    by_task = {}
    by_suite = {}
    for row in records:
        task_key = f"{row['suite']}/task_{row['task_id']:02d}"
        by_task.setdefault(task_key, []).append(row["success"])
        by_suite.setdefault(row["suite"], []).append(row["success"])
    summary = {
        "checkpoint": str(checkpoint),
        "action_chunk": action_chunk,
        "action_offset": action_offset,
        "completed_episodes": len(records),
        "successes": int(sum(row["success"] for row in records)),
        "success_rate": float(np.mean([row["success"] for row in records])) if records else 0.0,
        "suite_success_rate": {
            key: float(np.mean(values)) for key, values in sorted(by_suite.items())
        },
        "task_success_rate": {
            key: float(np.mean(values)) for key, values in sorted(by_task.items())
        },
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as stream:
        json.dump(summary, stream, indent=2, sort_keys=True)
    os.replace(temporary, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--suites", nargs="+", choices=SUITES, default=list(SUITES))
    parser.add_argument("--task-ids", nargs="+", type=int, default=list(range(10)))
    parser.add_argument("--trials", type=int, default=50)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--action-chunk", type=int, default=16)
    parser.add_argument(
        "--action-offset",
        type=int,
        default=0,
        help="Discard this many leading predicted actions before execution.",
    )
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--num-steps-wait", type=int, default=10)
    args = parser.parse_args()

    if args.action_chunk < 1 or args.action_offset < 0:
        raise ValueError("action-chunk must be positive and action-offset nonnegative")

    output = Path(args.output).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    records_path = output / "episodes.jsonl"
    summary_path = output / "summary.json"
    records = read_records(records_path)
    completed = {(row["suite"], row["task_id"], row["trial"]) for row in records}

    policy, cfg = load_policy(args.checkpoint, args.device)
    rotate_images = checkpoint_rotates_images(cfg)
    if policy.horizon - args.action_offset < args.action_chunk:
        raise ValueError(
            f"Policy predicts {policy.horizon} actions; after offset {args.action_offset}, "
            f"fewer than {args.action_chunk} actions remain"
        )
    if "task_id" not in cfg.shape_meta.obs:
        raise ValueError("Checkpoint is not the 40-task conditioned policy")

    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    total_requested = len(args.suites) * len(args.task_ids) * args.trials
    print(
        f"Evaluating {total_requested} episodes with action_chunk={args.action_chunk}, "
        f"action_offset={args.action_offset}; "
        f"rotate_images={rotate_images}; "
        f"already completed={len(completed)}",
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
                    for trial in range(args.trials):
                        key = (suite_name, task_id, trial)
                        if key in completed:
                            continue
                        started = time.monotonic()
                        env.reset()
                        obs = env.set_init_state(initial_states[trial % len(initial_states)])
                        policy.reset()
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
                            # Execute the requested aligned slice of the full prediction.
                            raw_actions = prediction["action_pred"][0].detach().cpu().numpy()
                            actions = raw_actions[
                                args.action_offset : args.action_offset + args.action_chunk
                            ]
                            if actions.shape != (args.action_chunk, 7):
                                raise RuntimeError(f"Unexpected action prediction shape {actions.shape}")
                            replans += 1
                            for action in actions:
                                obs, _, done, _ = env.step(action)
                                steps += 1
                                history.append(
                                    make_obs(obs, task_index, rotate_images=rotate_images)
                                )
                                success = bool(done or env.check_success())
                                if success or steps >= max_steps:
                                    break

                        row = {
                            "suite": suite_name,
                            "task_id": task_id,
                            "task_index": task_index,
                            "trial": trial,
                            "success": int(success),
                            "steps": steps,
                            "replans": replans,
                            "action_chunk": args.action_chunk,
                            "action_offset": args.action_offset,
                            "elapsed_seconds": time.monotonic() - started,
                        }
                        record_stream.write(json.dumps(row, sort_keys=True) + "\n")
                        record_stream.flush()
                        records.append(row)
                        completed.add(key)
                        write_summary(
                            summary_path,
                            records,
                            args.checkpoint,
                            args.action_chunk,
                            args.action_offset,
                        )
                        print(
                            f"[{len(completed)}/{total_requested}] {suite_name} "
                            f"task={task_id} trial={trial} success={int(success)} "
                            f"steps={steps} replans={replans} "
                            f"rate={np.mean([r['success'] for r in records]):.3f}",
                            flush=True,
                        )
                finally:
                    env.close()

    write_summary(
        summary_path, records, args.checkpoint, args.action_chunk, args.action_offset
    )
    print(f"Complete. Results: {summary_path}", flush=True)


if __name__ == "__main__":
    main()
