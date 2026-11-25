from __future__ import annotations

from collections import deque
from copy import deepcopy
from dataclasses import dataclass, field

import numpy as np

from .calibration import Calibration
from .decoder import CartesianDecoder, action_array


@dataclass(frozen=True)
class SchedulerConfig:
    strategy_name = "vtr_without_dynamic_chunk_size_mapping"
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
    mode: str = "coarse"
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
    fixed_execution: bool = False


class Scheduler:
    """Adaptive action-chunk scheduler with predictive truncation and commit-only state."""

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

    def reset(self, *, mode="coarse", current_position=None):
        if mode not in ("coarse", "fine"):
            raise ValueError("mode must be coarse or fine.")
        anchor = None if current_position is None else np.asarray(current_position, dtype=float).copy()
        if anchor is not None and (anchor.shape != (3,) or not np.isfinite(anchor).all()):
            raise ValueError("current_position must be a finite (3,) vector.")
        self._state = DetectorState(mode=mode, current_position=anchor)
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
        return state.fast_ewma / denominator

    def _advance(self, state, speed, *, detect=True):
        p = self.config
        if state.fast_ewma is None:
            state.fast_ewma = state.slow_ewma = float(speed)
        else:
            state.fast_ewma += p.alpha_fast * (speed - state.fast_ewma)
            state.slow_ewma += p.alpha_slow * (speed - state.slow_ewma)
        state.total_executed_steps += 1
        ratio = self._ratio(state)
        enter = detect and ratio < p.enter_ratio
        leave = detect and ratio > p.exit_ratio
        state.enter_count = state.enter_count + 1 if state.mode == "coarse" and enter else 0
        state.exit_count = state.exit_count + 1 if state.mode == "fine" and leave else 0
        event = None
        if state.enter_count >= p.enter_confirm:
            event = "enter_fine"
        elif state.exit_count >= p.exit_confirm:
            event = "exit_fine"
        return {
            "raw_speed": float(speed),
            "fast_ewma": state.fast_ewma,
            "slow_ewma": state.slow_ewma,
            "ratio": ratio,
            "enter_count": state.enter_count,
            "exit_count": state.exit_count,
            "mode": state.mode,
            "detected_event": event,
            "detection_enabled": detect,
        }

    @staticmethod
    def _switch(state, mode):
        if mode is not None and state.mode != mode:
            state.mode = mode
            state.enter_count = state.exit_count = 0

    def _decode(self, actions, anchor):
        speeds, end_position = self.decoder.decode(actions, anchor)
        speeds = np.asarray(speeds, dtype=float)
        if speeds.shape != (len(actions),) or not np.isfinite(speeds).all() or (speeds < 0).any():
            raise ValueError("Decoder must return one finite nonnegative speed per action.")
        return speeds, end_position

    def _log(self, record):
        if self.logger is not None:
            self.logger.write({"episode": self._episode, **record})

    def select_horizon(self, predicted_actions, *, current_position=None, fixed_horizon=None, max_horizon=None):
        if self._active is not None:
            raise RuntimeError("Commit or discard the current decision before querying again.")
        actions = action_array(predicted_actions)
        if fixed_horizon is not None and (
            not isinstance(fixed_horizon, int)
            or not 1 <= fixed_horizon <= min(len(actions), self.config.native_horizon)
        ):
            raise ValueError("fixed_horizon must fit the predicted actions and configured horizon.")
        if max_horizon is not None:
            if fixed_horizon is not None:
                raise ValueError("max_horizon and fixed_horizon are mutually exclusive.")
            if (not isinstance(max_horizon, int)
                    or isinstance(max_horizon, bool)
                    or not 1 <= max_horizon <= min(len(actions), self.config.native_horizon)):
                raise ValueError("max_horizon must fit the predicted actions and configured horizon.")
        anchor = self._state.current_position if current_position is None else current_position
        speeds, _ = self._decode(actions, anchor)
        ratio = self._ratio(self._state)
        # Legacy State two-mode horizons; no ratio mapping, smoothing,
        # quantization or mapping rate limit. All detection is unchanged.
        adaptive = min(len(actions), self.config.native_horizon
                       if self._state.mode == "coarse"
                       else self.config.adaptive_horizon_low)
        detection_enabled = self._episode_query_count >= self.config.warmup_queries
        self._episode_query_count += 1

        temp = deepcopy(self._state)
        rows, event, onset, confirm = [], None, None, None
        for j, speed in enumerate(speeds):
            row = self._advance(temp, speed, detect=detection_enabled)
            rows.append(row)
            if event is None and row["detected_event"] is not None:
                event, confirm = row["detected_event"], j
                count = (
                    self.config.enter_confirm if event == "enter_fine" else self.config.exit_confirm
                )
                onset = j - count + 1

        boundary = None if onset is None else max(0, onset)
        horizon = min(adaptive, len(actions))
        if max_horizon is not None:
            horizon = min(horizon, max_horizon)
        transition = transition_after = None
        reason = "maximum_execution_prefix" if max_horizon is not None and horizon < adaptive else "two_mode_horizon"
        if event is not None and boundary <= horizon:
            horizon = min(horizon, max(self.config.h_min, boundary))
            transition = "fine" if event == "enter_fine" else "coarse"
            transition_after = horizon
            reason = (
                f"{event}_minimum_prefix"
                if boundary < self.config.h_min
                else f"{event}_boundary"
            )
        horizon = max(1, min(horizon, len(actions)))
        if fixed_horizon is not None:
            # Execute the requested prefix while detecting on committed actions.
            # Predicted events cannot truncate this fixed prefix or update state
            # from its unexecuted tail.
            horizon = fixed_horizon
            transition = transition_after = None
            reason = "fixed_execution_prefix"
        decision = Decision(
            self._query_id,
            self._state.total_executed_steps,
            horizon,
            adaptive,
            ratio,
            event,
            onset,
            boundary,
            confirm,
            transition,
            transition_after,
            reason,
            detection_enabled,
            fixed_horizon is not None,
        )
        self._query_id += 1
        self._active = {
            "decision": decision,
            "committed": 0,
            "anchor": None if anchor is None else np.asarray(anchor, dtype=float).copy(),
            "action_dim": actions.shape[1],
            "runtime_transition": None,
            "runtime_transition_after": None,
        }
        for j, row in enumerate(rows):
            self._log(
                {
                    "kind": "prediction",
                    "query_id": decision.query_id,
                    "local_step": j,
                    **row,
                    "ratio_at_query": ratio,
                    "adaptive_horizon": adaptive,
                    "selected_horizon": horizon,
                    "event_boundary": boundary,
                    "replan_reason": reason,
                }
            )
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
        mode_changed = False
        for j, speed in enumerate(speeds):
            step = offset + j
            mode_before = self._state.mode
            row = self._advance(self._state, speed, detect=decision.detection_enabled)
            self._state.speed_buffer.append(float(speed))

            # A predicted transition is deliberately applied only at its selected
            # execution boundary. This keeps the old mode active through h_min.
            if decision.pending_transition is None and row["detected_event"] is not None:
                if self._active["runtime_transition"] is None:
                    self._active["runtime_transition"] = (
                        "fine" if row["detected_event"] == "enter_fine" else "coarse"
                    )
                    self._active["runtime_transition_after"] = max(
                        self.config.h_min,
                        step + 1,
                    )
            target = decision.pending_transition
            switch_after = decision.transition_after
            if target is None:
                target = self._active["runtime_transition"]
                switch_after = self._active["runtime_transition_after"]
            if switch_after is not None and step + 1 >= switch_after:
                self._switch(self._state, target)
                if decision.fixed_execution:
                    # A fixed prefix can cross several confirmed transitions.
                    self._active["runtime_transition"] = None
                    self._active["runtime_transition_after"] = None
            mode_changed |= mode_before != self._state.mode
            self._log(
                {
                    "kind": "executed",
                    "query_id": decision.query_id,
                    "local_step": step,
                    **row,
                    "mode_before": mode_before,
                    "mode_after": self._state.mode,
                    "mode_changed": mode_before != self._state.mode,
                    "adaptive_horizon": decision.adaptive_horizon,
                    "selected_horizon": decision.horizon,
                }
            )

        if offset == 0:
            self._state.last_horizon = decision.horizon
        self._state.current_position = end_position
        self._active["committed"] += len(actions)
        if self._active["committed"] == decision.horizon:
            self._active = None
        return mode_changed

    def discard(self, decision):
        if self._active is None or self._active["decision"] is not decision:
            raise ValueError("Decision is not active.")
        self._active = None
