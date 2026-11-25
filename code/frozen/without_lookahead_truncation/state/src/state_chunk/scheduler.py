from __future__ import annotations

from collections import deque
from copy import deepcopy
from dataclasses import dataclass, field

from typing import ClassVar

import numpy as np

from .calibration import Calibration
from .decoder import CartesianDecoder, action_array


@dataclass(frozen=True)
class SchedulerConfig:
    strategy_name: ClassVar[str] = "vtr_without_lookahead_truncation"
    # PI0 predicts 50 actions; adapt execution across the full configured range.
    native_horizon: int = 50
    h_min: int = 3
    adaptive_horizon_low: int = 10
    adaptive_horizon_high: int = 50
    # Compatibility alias used by the existing PI0 evaluation entry point.
    # When provided, it becomes adaptive_horizon_low.
    fine_horizon_max: int | None = None
    adaptive_horizon_quantum: int = 5
    horizon_smoothing: float = 1.0
    max_horizon_change: int | None = 10
    alpha_fast: float = 0.50
    alpha_slow: float = 0.12
    enter_ratio: float = 0.80
    enter_confirm: int = 2
    exit_ratio: float = 1.20
    exit_confirm: int = 3
    epsilon_fraction: float = 0.05
    warmup_queries: int = 0

    def __post_init__(self):
        if self.fine_horizon_max is not None:
            if not isinstance(self.fine_horizon_max, int) or self.fine_horizon_max < 1:
                raise ValueError("fine_horizon_max must be None or a positive integer.")
            object.__setattr__(self, "adaptive_horizon_low", self.fine_horizon_max)
        integer_fields = (
            "native_horizon",
            "h_min",
            "adaptive_horizon_low",
            "adaptive_horizon_high",
            "adaptive_horizon_quantum",
            "enter_confirm",
            "exit_confirm",
        )
        for key in integer_fields:
            if not isinstance(getattr(self, key), int) or getattr(self, key) < 1:
                raise ValueError(f"{key} must be a positive integer.")
        if self.max_horizon_change is not None and (
            not isinstance(self.max_horizon_change, int) or self.max_horizon_change < 1
        ):
            raise ValueError("max_horizon_change must be None or a positive integer.")
        if self.adaptive_horizon_low > self.adaptive_horizon_high:
            raise ValueError("adaptive_horizon_low cannot exceed adaptive_horizon_high.")
        if self.adaptive_horizon_high > self.native_horizon:
            raise ValueError("adaptive_horizon_high cannot exceed native_horizon.")
        if self.h_min > self.adaptive_horizon_low:
            raise ValueError("h_min cannot exceed adaptive_horizon_low.")
        if not 0 < self.alpha_slow < self.alpha_fast <= 1:
            raise ValueError("Require 0 < alpha_slow < alpha_fast <= 1.")
        if not 0 < self.horizon_smoothing <= 1:
            raise ValueError("horizon_smoothing must be in (0, 1].")
        if not 0 <= self.enter_ratio < self.exit_ratio:
            raise ValueError("Require 0 <= enter_ratio < exit_ratio.")
        if not np.isfinite(self.epsilon_fraction) or self.epsilon_fraction < 0:
            raise ValueError("epsilon_fraction must be finite and nonnegative.")
        if not isinstance(self.warmup_queries, int) or self.warmup_queries < 0:
            raise ValueError("warmup_queries must be a nonnegative integer.")

    def horizons(self, output_length):
        """Compatibility view: maximum coarse and minimum adaptive horizons."""
        if int(output_length) < 1:
            raise ValueError("output_length must be positive.")
        return (
            self.native_horizon,
            min(self.native_horizon, self.adaptive_horizon_low, int(output_length)),
        )

    def adaptive_horizon(self, ratio, output_length, previous_horizon=None):
        """Map an executed-state EWMA ratio to a quantized, rate-limited horizon."""
        upper = min(self.native_horizon, self.adaptive_horizon_high, int(output_length))
        lower = min(self.adaptive_horizon_low, upper)
        if ratio is None:
            raw = float(upper)
        else:
            z = np.clip(
                (float(ratio) - self.enter_ratio) / (self.exit_ratio - self.enter_ratio),
                0.0,
                1.0,
            )
            raw = lower + z * (upper - lower)
        if previous_horizon is not None:
            raw = (
                self.horizon_smoothing * raw
                + (1.0 - self.horizon_smoothing) * previous_horizon
            )
            if self.max_horizon_change is not None:
                raw = np.clip(
                    raw,
                    previous_horizon - self.max_horizon_change,
                    previous_horizon + self.max_horizon_change,
                )
        quantum = self.adaptive_horizon_quantum
        # Anchor quantization at H_low and preserve both requested endpoints.
        if raw <= lower:
            return int(lower)
        if raw >= upper:
            return int(upper)
        quantized = int(lower + np.floor((raw - lower) / quantum + 0.5) * quantum)
        return int(np.clip(quantized, lower, upper))


@dataclass
class DetectorState:
    fast_ewma: float | None = None
    slow_ewma: float | None = None
    mode: str = "mapping_only"
    enter_count: int = 0
    exit_count: int = 0
    total_executed_steps: int = 0
    last_horizon: int | None = None
    speed_buffer: deque = field(default_factory=lambda: deque(maxlen=16))
    current_position: np.ndarray | None = None


@dataclass(frozen=True)
class Decision:
    query_id: int
    start_step: int
    horizon: int
    adaptive_horizon: int
    ratio_at_query: float | None
    event: str | None
    onset: int | None
    boundary: int | None
    confirm: int | None
    pending_transition: str | None
    transition_after: int | None
    replan_reason: str
    detection_enabled: bool


class Scheduler:
    """State5: executed-state ratio mapping without detection or early replans.

    Configuration and horizon mapping are an independent snapshot of State2.
    The compatibility mode is always ``mapping_only``; event-related Decision
    fields are always empty. Only acknowledged actions update the EWMA state.
    """

    def __init__(self, calibration: Calibration, *, decoder=None, config=None, logger=None):
        self.calibration = calibration
        self.decoder = decoder if decoder is not None else CartesianDecoder()
        self.config = config if config is not None else SchedulerConfig()
        if calibration.decoder_signature is not None and (
            calibration.decoder_signature != self.decoder.signature()
        ):
            raise ValueError("Calibration and runtime decoder signatures must match.")
        self.logger = logger
        self._state = DetectorState()
        self._active = None
        self._query_id = 0
        self._episode_query_count = 0
        self._episode = 0

    @property
    def state(self):
        return deepcopy(self._state)

    @property
    def has_pending_decision(self):
        return self._active is not None

    def reset(self, *, mode="mapping_only", current_position=None):
        # Accept legacy reset arguments without introducing phase semantics.
        if mode not in ("coarse", "fine", "mapping_only"):
            raise ValueError("mode must be coarse, fine or mapping_only.")
        anchor = None if current_position is None else np.asarray(current_position, dtype=float).copy()
        if anchor is not None and (anchor.shape != (3,) or not np.isfinite(anchor).all()):
            raise ValueError("current_position must be a finite (3,) vector.")
        self._state = DetectorState(current_position=anchor)
        self._active = None
        self._episode_query_count = 0
        self._episode += 1

    def _ratio(self, state):
        if state.fast_ewma is None or state.slow_ewma is None:
            return None
        denominator = max(
            state.slow_ewma,
            self.config.epsilon_fraction * self.calibration.v_ref,
        )
        # A neutral ratio for the optional epsilon=0 / all-zero-history case.
        return state.fast_ewma / denominator if denominator > 0 else 1.0

    def _decode(self, actions, anchor):
        speeds, end_position = self.decoder.decode(actions, anchor)
        speeds = np.asarray(speeds, dtype=float)
        if speeds.shape != (len(actions),) or not np.isfinite(speeds).all() or (speeds < 0).any():
            raise ValueError("Decoder must return one finite nonnegative speed per action.")
        return speeds, end_position

    def _log(self, record):
        if self.logger is not None:
            self.logger.write({"episode": self._episode, **record})

    def select_horizon(self, predicted_actions, *, current_position=None, max_horizon=None):
        if self._active is not None:
            raise RuntimeError("Commit or discard the current decision before querying again.")
        actions = action_array(predicted_actions)
        if max_horizon is not None and (isinstance(max_horizon, bool) or not isinstance(max_horizon, int) or not 1 <= max_horizon <= min(len(actions), self.config.native_horizon)):
            raise ValueError("max_horizon must fit the prediction and configured horizon")
        anchor = self._state.current_position if current_position is None else current_position
        if anchor is not None:
            anchor = np.asarray(anchor, dtype=float)
            if anchor.shape != (3,) or not np.isfinite(anchor).all():
                raise ValueError("current_position must be a finite (3,) vector.")
        # No predicted-action scan, simulated detector, or boundary truncation.
        ratio = self._ratio(self._state)
        horizon = self.config.adaptive_horizon(
            ratio, len(actions), self._state.last_horizon,
        )
        if max_horizon is not None:
            horizon = min(horizon, max_horizon)
        decision = Decision(
            query_id=self._query_id,
            start_step=self._state.total_executed_steps,
            horizon=horizon,
            adaptive_horizon=horizon,
            ratio_at_query=ratio,
            event=None,
            onset=None,
            boundary=None,
            confirm=None,
            pending_transition=None,
            transition_after=None,
            replan_reason="mapping_only",
            detection_enabled=False,
        )
        self._query_id += 1
        self._episode_query_count += 1
        self._active = {
            "decision": decision,
            "committed": 0,
            "anchor": None if anchor is None else anchor.copy(),
            "action_dim": actions.shape[1],
        }
        self._log({
            "kind": "decision",
            "strategy": self.config.strategy_name,
            "query_id": decision.query_id,
            "start_step": decision.start_step,
            "ratio_at_query": ratio,
            "adaptive_horizon": horizon,
            "selected_horizon": horizon,
            "event_boundary": None,
            "detected_event": None,
            "detection_enabled": False,
            "replan_reason": "mapping_only",
        })
        return decision

    def commit(self, executed_actions, decision):
        if self._active is None or self._active["decision"] is not decision:
            raise ValueError("Stale, foreign, or completed decision.")
        raw = np.asarray(executed_actions)
        if raw.shape == (0, self._active["action_dim"]):
            return False
        actions = action_array(executed_actions)
        offset = self._active["committed"]
        if actions.shape[1] != self._active["action_dim"] or offset + len(actions) > decision.horizon:
            raise ValueError("Commit must fit the selected prefix and action dimension.")
        anchor = self._active["anchor"] if offset == 0 else self._state.current_position
        speeds, end_position = self._decode(actions, anchor)
        for j, speed in enumerate(speeds):
            if self._state.fast_ewma is None:
                self._state.fast_ewma = self._state.slow_ewma = float(speed)
            else:
                self._state.fast_ewma += self.config.alpha_fast * (speed - self._state.fast_ewma)
                self._state.slow_ewma += self.config.alpha_slow * (speed - self._state.slow_ewma)
            self._state.total_executed_steps += 1
            self._state.speed_buffer.append(float(speed))
            self._log({
                "kind": "executed",
                "query_id": decision.query_id,
                "local_step": offset + j,
                "raw_speed": float(speed),
                "fast_ewma": self._state.fast_ewma,
                "slow_ewma": self._state.slow_ewma,
                "ratio": self._ratio(self._state),
                "enter_count": 0,
                "exit_count": 0,
                "mode": "mapping_only",
                "mode_before": "mapping_only",
                "mode_after": "mapping_only",
                "mode_changed": False,
                "detected_event": None,
                "detection_enabled": False,
                "adaptive_horizon": decision.adaptive_horizon,
                "selected_horizon": decision.horizon,
            })
        if offset == 0:
            self._state.last_horizon = decision.horizon
        self._state.current_position = end_position
        self._active["committed"] += len(actions)
        if self._active["committed"] == decision.horizon:
            self._active = None
        # No execution-time transition detection, and never request a replan.
        return False

    def discard(self, decision):
        if self._active is None or self._active["decision"] is not decision:
            raise ValueError("Decision is not active.")
        self._active = None



