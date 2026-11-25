"""Adapt PACE's valley selector to LIBERO's delta Cartesian actions.

PACE's original signal is absolute joint position. LIBERO actions contain six
Cartesian increments and a gripper command, so we integrate the six increments
before applying the same PACE selector and calibrator. Calibration and inference
must use the same representation and control frequency.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import zipfile

import numpy as np


ROOT = Path(__file__).resolve().parent
DEFAULT_PACE_SOURCE = ROOT.parent / "PACE" / "pace" / "src"
DEFAULT_DEMOS = ROOT.parent / "DP" / "liberodata"
ARM = (slice(0, 6),)


def load_pace(source: Path = DEFAULT_PACE_SOURCE):
    source = source.expanduser().resolve()
    if not (source / "pace" / "core.py").is_file():
        raise FileNotFoundError(f"PACE source not found: {source}")
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))
    from pace import PaceConfig, select_horizon
    from pace.calibration import calibrate

    return PaceConfig, select_horizon, calibrate


def integrated_pose(actions: np.ndarray) -> np.ndarray:
    """Map (T,7) delta XYZ/axis-angle/gripper actions to (T,6) pose paths."""
    actions = np.asarray(actions)
    if actions.ndim != 2 or actions.shape[1] != 7 or not len(actions):
        raise ValueError("LIBERO actions must have shape (T, 7) with T > 0")
    if not np.isfinite(actions).all():
        raise ValueError("LIBERO actions must be finite")
    return np.cumsum(actions[:, :6].astype(np.float64), axis=0)


def _read_zarr_array(archive: zipfile.ZipFile, key: str) -> np.ndarray:
    """Read the uncompressed Zarr v2 arrays in the local LIBERO demo archives."""
    meta = json.loads(archive.read(f"{key}/.zarray"))
    if meta["zarr_format"] != 2 or meta["compressor"] is not None or meta["filters"] is not None:
        raise ValueError(f"Unsupported Zarr encoding for {key}")
    shape = tuple(meta["shape"])
    chunks = tuple(meta["chunks"])
    if any(length > chunk for length, chunk in zip(shape, chunks)):
        raise ValueError(f"Expected one chunk for {key}; found shape={shape}, chunks={chunks}")
    chunk_name = ".".join("0" for _ in shape)
    array = np.frombuffer(archive.read(f"{key}/{chunk_name}"), dtype=np.dtype(meta["dtype"]))
    return array.reshape(shape, order=meta["order"])


def demonstration_poses(path: Path):
    with zipfile.ZipFile(path) as archive:
        actions = _read_zarr_array(archive, "data/action")
        ends = _read_zarr_array(archive, "meta/episode_ends")
    if actions.ndim != 2 or actions.shape[1] != 7:
        raise ValueError(f"Unexpected demonstration actions in {path}: {actions.shape}")
    if np.any(np.diff(ends) <= 0) or ends[-1] != len(actions):
        raise ValueError(f"Invalid episode boundaries in {path}")
    start = 0
    for end in ends:
        yield integrated_pose(actions[start:int(end)])
        start = int(end)


def calibrate_task(demos_root: Path, suite: str, task_name: str, config, calibrate):
    path = demos_root.expanduser().resolve() / suite / f"{task_name}_demo.hdf5.zarr.zip"
    if not path.is_file():
        raise FileNotFoundError(f"PACE demonstration archive not found: {path}")
    result = calibrate(demonstration_poses(path), config=config, arms=ARM)
    return result, path


def select_libero_horizon(actions: np.ndarray, threshold: float, config, selector, max_horizon: int):
    return selector(
        integrated_pose(actions),
        threshold,
        config=config,
        arms=ARM,
        max_horizon=max_horizon,
    )
