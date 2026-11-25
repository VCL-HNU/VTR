#!/usr/bin/env python3
"""Run LeRobot's MetaWorld evaluator with State2-controlled PI0 chunks.

The normal evaluator calls select_action(), which consumes a fixed 50-action
queue. This entry point replaces only its rollout function; metrics, task
construction, preprocessing, postprocessing and seeds remain unchanged.
"""

from __future__ import annotations

from copy import deepcopy
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from tqdm import trange

from lerobot.scripts import lerobot_eval as evaluation
from lerobot.envs.utils import add_envs_task, check_env_attributes_and_types, preprocess_observation
from lerobot.utils.constants import ACTION, OBS_STR
from lerobot.utils.utils import inside_slurm


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "state2" / "src"))
from state_chunk import Calibration, CartesianDecoder, Scheduler, SchedulerConfig  # noqa: E402


CONFIG = SchedulerConfig(**json.loads(os.environ["PI0_MT_STATE2_CONFIG"]))
TRACE_PATH = Path(os.environ["PI0_MT_STATE2_TRACE"])
CALIBRATION_PATH = os.environ.get("PI0_MT_STATE2_CALIBRATION")
CLIP_SCHEDULER_ACTIONS = os.environ.get("PI0_MT_STATE2_CLIP_ACTIONS", "0") == "1"
CALIBRATION = Calibration.load(CALIBRATION_PATH) if CALIBRATION_PATH else Calibration(
    v_ref=1.0,
    decoder_signature=CartesianDecoder("delta", dt=1.0).signature(),
    source="MetaWorld XYZ action scale; used only for the 0.05*v_ref denominator floor",
)


def rollout(
    env,
    policy,
    env_preprocessor,
    env_postprocessor,
    preprocessor,
    postprocessor,
    seeds=None,
    return_observations=False,
    render_callback=None,
):
    if not isinstance(policy, nn.Module):
        raise TypeError("Expected a torch policy")
    if env.num_envs != 1:
        raise ValueError("State2 MetaWorld evaluation requires --eval.batch_size=1")
    if policy.config.chunk_size != CONFIG.native_horizon:
        raise ValueError("Checkpoint chunk_size does not match State2 native_horizon")

    policy.reset()
    observation, _ = env.reset(seed=seeds)
    if render_callback is not None:
        render_callback(env)
    task = env.call("task")[0]
    scheduler = Scheduler(CALIBRATION, decoder=CartesianDecoder("delta", dt=1.0), config=CONFIG)
    scheduler.reset()
    all_observations, all_actions, all_rewards, all_successes, all_dones = [], [], [], [], []
    done = np.array([False])
    max_steps = env.call("_max_episode_steps")[0]
    check_env_attributes_and_types(env)
    step = 0
    TRACE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with TRACE_PATH.open("a", buffering=1) as trace, trange(
        max_steps,
        desc=f"State2 rollout {task}, at most {max_steps} steps",
        disable=inside_slurm(),
        leave=False,
    ) as progress:
        while not np.all(done) and step < max_steps:
            policy_obs = preprocess_observation(observation)
            policy_obs = add_envs_task(env, policy_obs)
            policy_obs = env_preprocessor(policy_obs)
            policy_obs = preprocessor(policy_obs)
            with torch.inference_mode():
                chunk = policy.predict_action_chunk(policy_obs)
                chunk = postprocessor(chunk)
                chunk = env_postprocessor({ACTION: chunk})[ACTION]
            actions = chunk.detach().to("cpu").numpy()
            if actions.shape != (1, CONFIG.native_horizon, 4):
                raise ValueError(f"Expected chunk [1, {CONFIG.native_horizon}, 4], got {actions.shape}")
            if not np.isfinite(actions).all():
                raise ValueError("PI0 generated non-finite MetaWorld actions")
            # Only the scheduling proxy changes. The simulator still receives
            # the original actions and performs its original internal clipping.
            scheduler_actions = np.clip(actions, -1, 1) if CLIP_SCHEDULER_ACTIONS else actions

            decision = scheduler.select_horizon(scheduler_actions[0])
            selected = decision.horizon
            executed = 0
            mode_before = scheduler.state.mode
            try:
                for action in actions[0, :selected]:
                    if return_observations:
                        all_observations.append(deepcopy(preprocess_observation(observation)))
                    action_numpy = action[None, :]
                    observation, reward, terminated, truncated, info = env.step(action_numpy)
                    if render_callback is not None:
                        render_callback(env)
                    final_info = info.get("final_info")
                    successes = (
                        final_info["is_success"].tolist() if isinstance(final_info, dict) else [False]
                    )
                    done = terminated | truncated | done
                    if step + 1 == max_steps:
                        done = np.ones_like(done, dtype=bool)
                    all_actions.append(torch.from_numpy(action_numpy))
                    all_rewards.append(torch.from_numpy(reward))
                    all_dones.append(torch.from_numpy(done.copy()))
                    all_successes.append(torch.tensor(successes))
                    switched = scheduler.commit(scheduler_actions[:, executed], decision)
                    step += 1
                    executed += 1
                    progress.update()
                    progress.set_postfix({"success": bool(np.any(successes)), "chunk": executed})
                    if np.all(done) or (switched and executed >= CONFIG.h_min):
                        break
            finally:
                if scheduler.has_pending_decision:
                    scheduler.discard(decision)
            trace.write(
                json.dumps(
                    {
                        "task": task,
                        "seed": seeds[0] if seeds else None,
                        "step": step,
                        "selected": selected,
                        "executed": executed,
                        "mode_before": mode_before,
                        "mode_after": scheduler.state.mode,
                        "ratio": decision.ratio_at_query,
                        "event": decision.event,
                        "reason": decision.replan_reason,
                        "done": bool(np.all(done)),
                        **({"speeds": np.linalg.norm(scheduler_actions[0, :executed, :3], axis=1).tolist()}
                           if CLIP_SCHEDULER_ACTIONS else {}),
                    },
                    allow_nan=False,
                ) + "\n"
            )

    if return_observations:
        all_observations.append(deepcopy(preprocess_observation(observation)))
    result = {
        ACTION: torch.stack(all_actions, dim=1),
        "reward": torch.stack(all_rewards, dim=1),
        "success": torch.stack(all_successes, dim=1),
        "done": torch.stack(all_dones, dim=1),
    }
    if return_observations:
        result[OBS_STR] = {
            key: torch.stack([obs[key] for obs in all_observations], dim=1)
            for key in all_observations[0]
        }
    if hasattr(policy, "use_original_modules"):
        policy.use_original_modules()
    record = {
        "task": task,
        "seed": int(seeds[0]) if seeds else None,
        "success": bool(result["success"].any().item()),
        "steps": step,
    }
    with (TRACE_PATH.parent / "episodes.jsonl").open("a") as stream:
        stream.write(json.dumps(record, allow_nan=False) + "\n")
    return result


if __name__ == "__main__":
    evaluation.rollout = rollout
    evaluation.main()
