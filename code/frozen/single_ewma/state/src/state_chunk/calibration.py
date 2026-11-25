from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Calibration:
    """Shared reference speed plus optional single-EWMA calibration metadata."""

    v_ref: float
    sigma_d: float = 0.0
    alpha: float = 0.60
    window: int = 16
    sample_count: int = 0
    decoder_signature: dict | None = None
    source: str = "user-provided"

    def __post_init__(self):
        if not np.isfinite(self.v_ref) or self.v_ref <= 0:
            raise ValueError("v_ref must be positive and finite.")
        if not np.isfinite(self.sigma_d) or self.sigma_d < 0:
            raise ValueError("sigma_d must be finite and nonnegative.")
        if not 0 < self.alpha <= 1:
            raise ValueError("alpha must be in (0, 1].")

    def save(self, path):
        Path(path).write_text(json.dumps(asdict(self), indent=2) + "\n")

    @classmethod
    def load(cls, path):
        payload = json.loads(Path(path).read_text())
        # Read existing State/State2 demonstration calibrations without changing them.
        slow_alpha = payload.pop("alpha_slow", 0.60)
        payload.pop("alpha_fast", None)
        payload.setdefault("alpha", slow_alpha)
        return cls(**payload)


def calibrate_speeds(
    episodes, *, alpha=0.60, window=16, decoder_signature=None,
    source="training demonstrations",
):
    if not 0 < alpha <= 1 or window < 1:
        raise ValueError("Invalid EWMA parameters or window.")
    all_speeds, residuals = [], []
    for episode in episodes:
        speeds = np.asarray(episode, dtype=float)
        if speeds.ndim != 1 or not len(speeds) or not np.isfinite(speeds).all():
            raise ValueError("Each episode must contain finite speeds.")
        if (speeds < 0).any():
            raise ValueError("Speeds must be nonnegative.")
        ewma = float(speeds[0])
        for speed in speeds:
            residuals.append(float(speed) - ewma)
            ewma = alpha * float(speed) + (1.0 - alpha) * ewma
        all_speeds.extend(speeds)
    if not all_speeds:
        raise ValueError("At least one episode is required.")
    residuals = np.asarray(residuals)
    return Calibration(
        v_ref=float(np.quantile(all_speeds, 0.95)),
        sigma_d=float(1.4826 * np.median(np.abs(residuals - np.median(residuals)))),
        alpha=alpha, window=window, sample_count=len(all_speeds),
        decoder_signature=decoder_signature, source=source,
    )


def calibrate_actions(episodes, decoder, *, initial_positions=None, **kwargs):
    episodes = list(episodes)
    anchors = [None] * len(episodes) if initial_positions is None else list(initial_positions)
    if len(episodes) != len(anchors):
        raise ValueError("Supply one initial position per episode.")
    speeds = [decoder.decode(actions, anchor)[0] for actions, anchor in zip(episodes, anchors)]
    return calibrate_speeds(speeds, decoder_signature=decoder.signature(), **kwargs)
