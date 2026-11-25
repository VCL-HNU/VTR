from __future__ import annotations

from collections import deque
from copy import deepcopy
from dataclasses import dataclass, field

import numpy as np

from .calibration import Calibration
from .decoder import CartesianDecoder, action_array


@dataclass(frozen=True)
class SchedulerConfig:
    # None: derive both horizons from the full policy output on every query.
    native_horizon: int | None = None
    # Minimum number of actions executed from a planned chunk before replanning.
    h_min: int = 2
    fine_horizon_min: int = 3
    fine_horizon_max: int = 6
    alpha_fast: float = 0.50
    alpha_slow: float = 0.12
    enter_ratio: float = 0.75
    enter_confirm: int = 2
    exit_ratio: float = 1.20
    exit_confirm: int = 2
    epsilon_fraction: float = 0.05
    # Let the detector establish its EWMA baseline before scheduling events.
    warmup_queries: int = 2

    def __post_init__(self):
        if self.native_horizon is not None and (
            not isinstance(self.native_horizon, int) or self.native_horizon < 2
        ):
            raise ValueError("native_horizon must be an integer >= 2.")
        for key in (
            "h_min",
            "fine_horizon_min",
            "fine_horizon_max",
            "enter_confirm",
            "exit_confirm",
        ):
            if not isinstance(getattr(self, key), int) or getattr(self, key) < 1:
                raise ValueError(f"{key} must be a positive integer.")
        if not isinstance(self.warmup_queries, int) or self.warmup_queries < 0:
            raise ValueError("warmup_queries must be a nonnegative integer.")
        if self.fine_horizon_min > self.fine_horizon_max:
            raise ValueError("fine_horizon_min cannot exceed fine_horizon_max.")
        if not 0 < self.alpha_slow < self.alpha_fast <= 1:
            raise ValueError("Require 0 < alpha_slow < alpha_fast <= 1.")
        for key in (
            "enter_ratio",
            "exit_ratio",
            "epsilon_fraction",
        ):
            if not np.isfinite(getattr(self, key)) or getattr(self, key) < 0:
                raise ValueError(f"{key} must be finite and nonnegative.")
        if self.enter_ratio >= self.exit_ratio:
            raise ValueError("enter_ratio must be smaller than exit_ratio.")

    def horizons(self, output_length):
        native = self.native_horizon if self.native_horizon is not None else output_length
        if native < 2:
            raise ValueError("Full policy chunk must contain at least two steps.")
        fine = min(max(native // 2, self.fine_horizon_min), self.fine_horizon_max)
        return native, min(native, fine)

    @classmethod
    def from_openpi(cls, config_name=None, **kwargs):
        """Read the installed checkout, without loading weights or constructing a model."""
        if config_name is None:
            from openpi.models.pi0_config import Pi0Config

            model = Pi0Config(pi05=True)
        else:
            from openpi.training.config import get_config

            model = get_config(config_name).model
        return cls(native_horizon=int(model.action_horizon), **kwargs)


@dataclass
class DetectorState:
    fast_ewma: float | None = None
    slow_ewma: float | None = None
    mode: str = "coarse"
    enter_count: int = 0
    exit_count: int = 0
    fine_enter_step: int = 0
    total_executed_steps: int = 0
    speed_buffer: deque = field(default_factory=lambda: deque(maxlen=16))
    current_position: np.ndarray | None = None


@dataclass(frozen=True)
class Decision:
    query_id: int
    start_step: int
    horizon: int
    h_long: int
    h_short: int
    event: str | None
    # Zero-based onset, possibly negative when confirmation spans queries.
    onset: int | None
    boundary: int | None
    confirm: int | None
    pending_transition: str | None
    # Number of actions that must finish before applying the planned transition.
    transition_after: int | None
    replan_reason: str
    detection_enabled: bool


class Scheduler:
    """Two-phase planner: select -> execute -> commit actual actions.

    Predictions only touch a deep copy. Partial commits are supported, including
    one action at a time. An unfinished decision must be explicitly discarded
    before replanning. State is owned by the scheduler; .state returns a snapshot.
    """

    def __init__(self, calibration: Calibration, *, decoder=None, config=None, logger=None):
        self.calibration = calibration
        self.decoder = decoder if decoder is not None else CartesianDecoder()
        self.config = config if config is not None else SchedulerConfig()
        if (
            calibration.decoder_signature is not None
            and calibration.decoder_signature != self.decoder.signature()
        ):
            raise ValueError("Calibration and runtime action representation/dt/indices must match.")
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

    def _advance(self, state, speed, *, detect=True):
        c, p = self.calibration, self.config
        if state.fast_ewma is None:
            state.fast_ewma = state.slow_ewma = float(speed)
        else:
            state.fast_ewma += p.alpha_fast * (speed - state.fast_ewma)
            state.slow_ewma += p.alpha_slow * (speed - state.slow_ewma)
        state.total_executed_steps += 1
        gap = state.fast_ewma - state.slow_ewma
        denominator = max(state.slow_ewma, p.epsilon_fraction * c.v_ref)
        ratio = state.fast_ewma / denominator
        enter_fine = detect and ratio < p.enter_ratio
        exit_fine = detect and ratio > p.exit_ratio
        state.enter_count = state.enter_count + 1 if state.mode == "coarse" and enter_fine else 0
        state.exit_count = state.exit_count + 1 if state.mode == "fine" and exit_fine else 0
        event = None
        if state.enter_count >= p.enter_confirm:
            event = "enter_fine"
        elif state.exit_count >= p.exit_confirm:
            event = "exit_fine"
        return {
            "raw_speed": float(speed),
            "fast_ewma": state.fast_ewma,
            "slow_ewma": state.slow_ewma,
            "gap": gap,
            "ratio": ratio,
            "ratio_denominator": denominator,
            "enter_ratio": p.enter_ratio,
            "exit_ratio": p.exit_ratio,
            "enter_count": state.enter_count,
            "exit_count": state.exit_count,
            "mode": state.mode,
            "detected_event": event,
            "detection_enabled": detect,
        }

    @staticmethod
    def _switch(state, mode):
        if state.mode != mode:
            state.mode = mode
            state.enter_count = state.exit_count = 0
            if mode == "fine":
                state.fine_enter_step = state.total_executed_steps

    def _log(self, record):
        if self.logger is not None:
            self.logger.write({"episode": self._episode, **record})

    def _decode(self, actions, anchor):
        speeds, end_position = self.decoder.decode(actions, anchor)
        speeds = np.asarray(speeds, dtype=float)
        if speeds.shape != (len(actions),) or not np.isfinite(speeds).all() or (speeds < 0).any():
            raise ValueError("Decoder must return one finite nonnegative speed per action.")
        if end_position is not None:
            end_position = np.asarray(end_position, dtype=float).copy()
            if end_position.shape != (3,) or not np.isfinite(end_position).all():
                raise ValueError("Decoder end_position must be a finite Cartesian (3,) vector or None.")
        return speeds, end_position

    def select_horizon(self, predicted_actions, *, current_position=None):
        if self._active is not None:
            raise RuntimeError("Commit or discard the current decision before querying again.")
        actions = action_array(predicted_actions)
        anchor = self._state.current_position if current_position is None else current_position
        speeds, _ = self._decode(actions, anchor)
        h_long, h_short = self.config.horizons(len(actions))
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
                    self.config.enter_confirm
                    if event == "enter_fine"
                    else self.config.exit_confirm
                )
                onset = j - count + 1
            # Keep the scan in the initial mode. Only the first event is scheduled.
        boundary = None if onset is None else max(0, onset)
        base = h_long if self._state.mode == "coarse" else h_short
        horizon, transition, transition_after = base, None, None
        reason = f"{self._state.mode}_default"
        if event:
            target = "fine" if event == "enter_fine" else "coarse"
            # Truncate at the first detected boundary and replan in the target
            # mode.  A boundary at the beginning still executes the configured
            # minimum prefix so repeated zero-action queries cannot livelock.
            if boundary <= min(base, len(actions)):
                horizon = max(self.config.h_min, boundary)
                horizon = min(horizon, base, len(actions))
                transition, transition_after = target, horizon
                reason = f"{event}_boundary" if boundary >= self.config.h_min else f"{event}_minimum_prefix"
            else:
                # The event lies beyond this mode's maximum horizon. Replan at
                # the normal boundary and detect it again from persistent state.
                horizon = min(base, len(actions))
                reason = f"{event}_beyond_horizon"

        horizon = max(1, min(horizon, len(actions)))
        decision = Decision(
            self._query_id,
            self._state.total_executed_steps,
            horizon,
            h_long,
            h_short,
            event,
            onset,
            boundary,
            confirm,
            transition,
            transition_after,
            reason,
            detection_enabled,
        )
        self._query_id += 1
        self._active = {
            "decision": decision,
            "committed": 0,
            "anchor": None if anchor is None else np.asarray(anchor, dtype=float).copy(),
            "action_dim": actions.shape[1],
        }
        for j, row in enumerate(rows):
            self._log(
                {
                    "kind": "prediction",
                    "query_id": decision.query_id,
                    "global_step": decision.start_step + j,
                    "local_step": j,
                    **row,
                    "event_boundary": boundary,
                    "event_onset": onset,
                    "event_confirm": confirm,
                    "selected_horizon": horizon,
                    "replan_reason": reason,
                    **self.decoder.auxiliary(actions[j]),
                }
            )
        return decision

    def commit(self, executed_actions, decision):
        """Call only after execution acknowledgement, with the actions actually sent.

        Several partial commits may consume one decision. Empty commit is a no-op.
        For absolute targets the observation anchor is used only for the first commit.
        Returns whether any acknowledged action changed the coarse/fine mode.
        """
        if self._active is None or self._active["decision"] is not decision:
            raise ValueError("Stale, foreign, or already completed decision.")
        raw = np.asarray(executed_actions)
        if raw.shape == (0, self._active["action_dim"]):
            return False
        actions = action_array(executed_actions)
        offset = self._active["committed"]
        if actions.shape[1] != self._active["action_dim"] or offset + len(actions) > decision.horizon:
            raise ValueError("Commit must fit the remaining selected prefix and action dimension.")
        anchor = self._active["anchor"] if offset == 0 else self._state.current_position
        speeds, end_position = self._decode(actions, anchor)
        # Validate the full batch before modifying persistent state.
        mode_changed_any = False
        for j, speed in enumerate(speeds):
            step = offset + j
            # Capture the externally visible mode before any transition caused by
            # this acknowledged action so execution traces and callers can request
            # an immediate replan when the mode changes.
            mode_before = self._state.mode
            if decision.transition_after == 0 and step == 0:
                self._switch(self._state, decision.pending_transition)
            row = self._advance(self._state, speed, detect=decision.detection_enabled)
            self._state.speed_buffer.append(float(speed))
            if row["detected_event"]:
                self._switch(self._state, "fine" if row["detected_event"] == "enter_fine" else "coarse")
            if decision.transition_after is not None and decision.transition_after == step + 1:
                self._switch(self._state, decision.pending_transition)
            mode_changed_any |= mode_before != self._state.mode
            self._log(
                {
                    "kind": "executed",
                    "query_id": decision.query_id,
                    "global_step": self._state.total_executed_steps - 1,
                    "local_step": step,
                    **row,
                    "mode_before": mode_before,
                    "mode_after": self._state.mode,
                    "mode_changed": mode_before != self._state.mode,
                    "event_boundary": decision.boundary,
                    "event_onset": decision.onset,
                    "event_confirm": decision.confirm,
                    "selected_horizon": decision.horizon,
                    "replan_reason": decision.replan_reason,
                    **self.decoder.auxiliary(actions[j]),
                }
            )
        self._state.current_position = end_position
        self._active["committed"] += len(actions)
        if self._active["committed"] == decision.horizon:
            self._log(
                {
                    "kind": "query_end",
                    "query_id": decision.query_id,
                    "global_step": decision.start_step,
                    "selected_horizon": decision.horizon,
                    "executed_horizon": self._active["committed"],
                    "status": "completed",
                }
            )
            self._active = None
        return mode_changed_any

    def discard(self, decision):
        """Drop an unexecuted suffix after interruption; keep already committed state."""
        if self._active is None or self._active["decision"] is not decision:
            raise ValueError("Decision is not active.")
        self._log(
            {
                "kind": "query_end",
                "query_id": decision.query_id,
                "global_step": decision.start_step,
                "selected_horizon": decision.horizon,
                "executed_horizon": self._active["committed"],
                "status": "discarded",
            }
        )
        self._active = None
