from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
import json
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Calibration:
    v_ref: float
    sigma_d: float
    alpha_fast: float = 0.50
    alpha_slow: float = 0.12
    window: int = 16
    sample_count: int = 0
    decoder_signature: dict | None = None
    source: str = "user-provided"

    def __post_init__(self):
        if not np.isfinite(self.v_ref) or self.v_ref <= 0:
            raise ValueError("v_ref must be positive; all-zero demonstrations cannot calibrate motion.")
        if not np.isfinite(self.sigma_d) or self.sigma_d < 0:
            raise ValueError("sigma_d must be finite and nonnegative.")
        if not 0 < self.alpha_slow < self.alpha_fast <= 1:
            raise ValueError("Require 0 < alpha_slow < alpha_fast <= 1.")
        if self.window < 1:
            raise ValueError("window must be positive.")

    def save(self, path):
        Path(path).write_text(json.dumps(asdict(self), indent=2) + "\n")

    @classmethod
    def load(cls, path):
        return cls(**json.loads(Path(path).read_text()))


def calibrate_speeds(
    episodes,
    *,
    alpha_fast=0.50,
    alpha_slow=0.12,
    window=16,
    decoder_signature=None,
    source="training demonstrations",
):
    """Q95 speed and MAD of trailing-median-detrended EWMA gaps.

    Reset filters/window at each episode boundary. No online calibration.
    """
    if not 0 < alpha_slow < alpha_fast <= 1 or window < 1:
        raise ValueError("Invalid EWMA parameters or window.")
    all_speeds, residuals = [], []
    for episode in episodes:
        speeds = np.asarray(episode, dtype=float)
        if speeds.ndim != 1 or not len(speeds) or not np.isfinite(speeds).all() or (speeds < 0).any():
            raise ValueError("Each episode must contain nonempty, finite, nonnegative speeds.")
        fast = slow = float(speeds[0])
        gaps = deque(maxlen=window)
        for speed in speeds:
            fast += alpha_fast * (speed - fast)
            slow += alpha_slow * (speed - slow)
            gap = fast - slow
            gaps.append(gap)
            residuals.append(gap - np.median(gaps))
        all_speeds.extend(speeds)
    if not all_speeds:
        raise ValueError("At least one training episode is required.")
    residuals = np.asarray(residuals)
    return Calibration(
        v_ref=float(np.quantile(all_speeds, 0.95)),
        sigma_d=float(1.4826 * np.median(np.abs(residuals - np.median(residuals)))),
        alpha_fast=alpha_fast,
        alpha_slow=alpha_slow,
        window=window,
        sample_count=len(all_speeds),
        decoder_signature=decoder_signature,
        source=source,
    )


def calibrate_actions(episodes, decoder, *, initial_positions=None, **kwargs):
    episodes = list(episodes)
    anchors = [None] * len(episodes) if initial_positions is None else list(initial_positions)
    if len(episodes) != len(anchors):
        raise ValueError("Supply one initial position per episode.")
    speeds = [decoder.decode(actions, anchor)[0] for actions, anchor in zip(episodes, anchors)]
    return calibrate_speeds(speeds, decoder_signature=decoder.signature(), **kwargs)
