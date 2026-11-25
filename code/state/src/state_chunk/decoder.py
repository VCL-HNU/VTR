from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np


def action_array(actions):
    array = np.asarray(actions, dtype=float)
    if array.ndim != 2 or array.shape[0] == 0 or array.shape[1] == 0:
        raise ValueError("Expected a nonempty, unbatched action array [T, D].")
    if not np.isfinite(array).all():
        raise ValueError("Actions must be finite.")
    return array


@dataclass(frozen=True)
class CartesianDecoder:
    """Decode final controller-space actions, never normalized/padded model tensors.

    dt=1 returns displacement per control step for delta/absolute actions.
    velocity mode already has speed units and must NOT be divided by dt.
    Absolute mode uses current_position -> first target, preserving one speed/action.
    For joint-space actions provide a custom decoder performing forward kinematics.
    """

    representation: Literal["delta", "absolute", "velocity"] = "delta"
    translation_indices: tuple[int, int, int] = (0, 1, 2)
    rotation_indices: tuple[int, ...] = (3, 4, 5)
    gripper_index: int | None = 6
    dt: float = 1.0

    def __post_init__(self):
        if self.representation not in ("delta", "absolute", "velocity"):
            raise ValueError("Joint/unknown actions need an explicit Cartesian adapter.")
        if not np.isfinite(self.dt) or self.dt <= 0:
            raise ValueError("dt must be positive and finite.")
        if len(self.translation_indices) != 3 or len(set(self.translation_indices)) != 3:
            raise ValueError("Select three distinct translation indices.")
        indices = (*self.translation_indices, *self.rotation_indices)
        if any(i < 0 for i in indices) or (self.gripper_index is not None and self.gripper_index < 0):
            raise ValueError("Indices must be nonnegative.")

    def signature(self):
        return {
            "representation": self.representation,
            "dt": self.dt,
            "translation_indices": list(self.translation_indices),
        }

    def decode(self, actions, current_position=None):
        actions = action_array(actions)
        if max(self.translation_indices) >= actions.shape[1]:
            raise ValueError("Action dimension does not contain the selected translation indices.")
        xyz = actions[:, self.translation_indices]
        end_position = None
        if self.representation == "absolute":
            anchor = np.asarray(current_position, dtype=float)
            if anchor.shape != (3,) or not np.isfinite(anchor).all():
                raise ValueError("Absolute targets require a finite current_position of shape (3,).")
            displacement = np.diff(np.vstack([anchor, xyz]), axis=0)
            speed = np.linalg.norm(displacement, axis=1) / self.dt
            end_position = xyz[-1].copy()
        else:
            speed = np.linalg.norm(xyz, axis=1)
            if self.representation == "delta":
                speed = speed / self.dt
        return speed, end_position

    def auxiliary(self, action):
        """Raw rotation commands and gripper are logged, not used for detection."""
        return {
            "rotation": [float(action[i]) for i in self.rotation_indices if i < len(action)],
            "gripper": float(action[self.gripper_index])
            if self.gripper_index is not None and self.gripper_index < len(action)
            else None,
        }
