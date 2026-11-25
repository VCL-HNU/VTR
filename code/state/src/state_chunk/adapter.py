from dataclasses import dataclass
from typing import Any

import numpy as np

from .decoder import action_array
from .scheduler import Decision, Scheduler


@dataclass(frozen=True)
class PlannedChunk:
    actions: np.ndarray
    decision: Decision
    policy_output: dict[str, Any]


class ScheduledPolicy:
    """Wrap an OpenPI local policy, websocket client, or DP callable returning a dict.

    infer_chunk plans a prefix; it never claims that returning an action executes it.
    Acknowledge actual commands with scheduler.commit only after env/robot execution.
    """

    def __init__(self, policy, scheduler: Scheduler, *, action_key="actions"):
        self.policy = policy
        self.scheduler = scheduler
        self.action_key = action_key

    def infer_chunk(self, observation, *, current_position=None):
        if self.scheduler.has_pending_decision:
            raise RuntimeError("Acknowledge or discard the previous chunk before requesting inference.")
        result = self.policy.infer(observation) if hasattr(self.policy, "infer") else self.policy(observation)
        if not isinstance(result, dict) or self.action_key not in result:
            raise ValueError(f"Policy must return a dict containing {self.action_key!r}.")
        full_actions = action_array(result[self.action_key])
        decision = self.scheduler.select_horizon(full_actions, current_position=current_position)
        return PlannedChunk(full_actions[: decision.horizon].copy(), decision, result)

    def reset(self, **kwargs):
        if hasattr(self.policy, "reset"):
            self.policy.reset()
        self.scheduler.reset(**kwargs)
