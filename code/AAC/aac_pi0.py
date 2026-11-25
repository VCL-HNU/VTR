"""Adapt the upstream AAC chunk selector to LeRobot PI0 LIBERO actions."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from action_optimization.action_entropy_pi05 import action_entropy_gausssian_bernoulli
from action_optimization.action_entropy_pi05 import action_magnitude


@dataclass(frozen=True)
class AACDecision:
    horizon: int
    sample_id: int
    entropy_horizon: int
    motion_horizon: int
    entropy: np.ndarray
    chunk_mean: np.ndarray
    motion: np.ndarray


def select_chunk(
    normalized_actions: np.ndarray,
    actions: np.ndarray,
    *,
    max_horizon: int = 16,
    min_horizon: int = 2,
    move_threshold: float = 0.2,
    sample_selector: str = "first",
) -> AACDecision:
    """Choose an AAC execution prefix from independently sampled PI0 chunks.

    Both inputs have shape [samples, model_horizon, 7]. The normalized actions
    are used for Gaussian entropy, while physical actions determine the motion
    floor and are ultimately executed in LIBERO. A nonpositive move threshold
    disables the motion floor.
    """
    normalized_actions = np.asarray(normalized_actions)
    actions = np.asarray(actions)
    if normalized_actions.shape != actions.shape or actions.ndim != 3 or actions.shape[-1] != 7:
        raise ValueError("Expected matching [samples, horizon, 7] action arrays")
    if actions.shape[0] < 2:
        raise ValueError("AAC entropy requires at least two independent action samples")
    if not np.isfinite(actions).all() or not np.isfinite(normalized_actions).all():
        raise ValueError("Action samples contain nonfinite values")
    if not 2 <= min_horizon <= max_horizon:
        raise ValueError("Expected 2 <= min_horizon <= max_horizon")
    horizon = min(max_horizon, actions.shape[1])
    if horizon < min_horizon:
        raise ValueError("Model horizon is shorter than min_horizon")
    actions = actions[:, :horizon]
    normalized_actions = normalized_actions[:, :horizon]

    if sample_selector == "first":
        sample_id = 0
    elif sample_selector == "medoid":
        flattened = normalized_actions.reshape(actions.shape[0], -1)
        sample_id = int(np.argmin(np.linalg.norm(flattened - flattened.mean(axis=0), axis=1)))
    else:
        raise ValueError(f"Unknown sample selector: {sample_selector}")

    prediction = {
        "normalized_action": normalized_actions,
        "action.end_effector_position": actions[:, :, :3],
        "action.end_effector_rotation": actions[:, :, 3:6],
        "action.gripper_close": actions[:, :, 6] >= 0,
    }
    breakdown = action_entropy_gausssian_bernoulli(prediction)
    means = np.asarray(breakdown["chunk_mean"], dtype=float)
    # The upstream selector detects the largest rise in mean prefix entropy.
    entropy_horizon = max(min_horizon, int(np.argmax(np.diff(means))) + 1)
    motion = np.asarray(action_magnitude(prediction, chunk_id=sample_id), dtype=float)
    if move_threshold > 0:
        crossings = np.flatnonzero(motion > move_threshold)
        motion_horizon = int(crossings[0]) + 2 if len(crossings) else horizon
    else:
        motion_horizon = min_horizon
    chosen = min(horizon, max(min_horizon, entropy_horizon, motion_horizon))
    return AACDecision(
        horizon=chosen,
        sample_id=sample_id,
        entropy_horizon=entropy_horizon,
        motion_horizon=motion_horizon,
        entropy=np.asarray(breakdown["total"], dtype=float),
        chunk_mean=means,
        motion=motion,
    )
