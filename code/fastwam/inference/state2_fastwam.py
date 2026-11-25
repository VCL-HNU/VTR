"""State2 scheduling of FastWAM chunks, committed after real simulator steps."""

from dataclasses import asdict
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "/mnt/disk/TaoKeyu/state2/src")
from state_chunk import Calibration, CartesianDecoder, Scheduler, SchedulerConfig


def requested_config():
    return SchedulerConfig(
        native_horizon=30, h_min=5,
        adaptive_horizon_low=10, adaptive_horizon_high=30,
        adaptive_horizon_quantum=5, horizon_smoothing=1.0,
        max_horizon_change=None,
        alpha_fast=0.50, alpha_slow=0.12,
        enter_ratio=0.75, enter_confirm=3,
        exit_ratio=1.2, exit_confirm=4,
        epsilon_fraction=0.05, warmup_queries=0,
    )


class CalibrationStore:
    def __init__(self, root):
        self.root = Path(root)
        manifest = json.loads((self.root / "manifest.json").read_text())
        self.paths = {item["task"]: self.root / item["calibration_path"] for item in manifest["tasks"]}

    def load(self, task):
        path = self.paths[task]
        calibration = Calibration.load(path)
        if calibration.sample_count <= 0:
            raise ValueError(f"Empty task calibration: {path}")
        if calibration.decoder_signature != CartesianDecoder("delta", dt=1.0).signature():
            raise ValueError(f"Task calibration does not match LIBERO delta XYZ units: {path}")
        return calibration


class TraceWriter:
    def __init__(self, stream, episode):
        self.stream, self.episode = stream, episode

    def write(self, record):
        self.stream.write(json.dumps({**record, "episode": self.episode}, allow_nan=False) + "\n")


class State2FastWAMController:
    def __init__(self, policy, postprocessor, config, calibration_store, context):
        if config.native_horizon > policy.config.action_horizon:
            raise ValueError("State2 execution cap exceeds FastWAM's predicted horizon")
        self.policy, self.postprocessor = policy, postprocessor
        self.config, self.calibration_store, self.context = config, calibration_store, context
        self.scheduler = self.decision = None
        self.stream = None
        self.task_output = None
        self.episode = -1
        self.index = 0
        self.awaiting_step = False
        self.pending_episode = True

    def reset(self):
        if self.scheduler is not None and self.scheduler.has_pending_decision:
            self.scheduler.discard(self.decision)
        if self.stream is not None:
            self.stream.close()
            self.stream = None
        self.scheduler = self.decision = None
        self.awaiting_step = False
        self.pending_episode = True

    def _start_episode(self):
        output, task = self.context()
        output = Path(output)
        if output != self.task_output:
            self.task_output, self.episode = output, -1
        self.episode += 1
        output.mkdir(parents=True, exist_ok=True)
        self.stream = (output / "state2_steps.jsonl").open("a", buffering=1)
        calibration = self.calibration_store.load(task)
        self.scheduler = Scheduler(
            calibration, decoder=CartesianDecoder("delta", dt=1.0),
            config=self.config, logger=TraceWriter(self.stream, self.episode),
        )
        self.scheduler.reset()
        self.stream.write(json.dumps({
            "kind": "metadata", "episode": self.episode, "task": task,
            "scheduler": asdict(self.config), "calibration": asdict(calibration),
            "action_offset": 0, "predicted_horizon": self.policy.config.action_horizon,
        }) + "\n")
        self.pending_episode = False

    @torch.inference_mode()
    def select_action(self, batch, *, noise=None):
        if self.awaiting_step:
            raise RuntimeError("Previous action has not been acknowledged by the simulator")
        if self.pending_episode:
            self._start_episode()
        if self.decision is None:
            start = time.perf_counter()
            input_summary = {}
            for key, value in batch.items():
                if isinstance(value, torch.Tensor):
                    finite = torch.isfinite(value)
                    input_summary[key] = {
                        "shape": list(value.shape), "dtype": str(value.dtype),
                        "finite": bool(finite.all()),
                        "min": float(value[finite].min()) if finite.any() else None,
                        "max": float(value[finite].max()) if finite.any() else None,
                    }
            if self.scheduler.state.total_executed_steps == 0:
                self.stream.write(json.dumps({"kind": "input_summary", "episode": self.episode, "inputs": input_summary}) + "\n")
                if self.episode == 0:
                    torch.save({key: value.detach().cpu() if isinstance(value, torch.Tensor) else value
                                for key, value in batch.items()}, self.task_output / "first_observation.pt")
            normalized = self.policy.predict_action_chunk(batch, noise=noise)
            expected = (1, self.policy.config.action_horizon, 7)
            if tuple(normalized.shape) != expected or not torch.isfinite(normalized).all():
                diagnostic = {
                    "output_shape": list(normalized.shape),
                    "expected_shape": list(expected),
                    "nonfinite_values": int((~torch.isfinite(normalized)).sum()),
                    "inputs": input_summary,
                }
                path = self.task_output / f"invalid_prediction_episode_{self.episode}.pt"
                torch.save({
                    "normalized": normalized.detach().cpu(),
                    "batch": {key: value.detach().cpu() if isinstance(value, torch.Tensor) else value for key, value in batch.items()},
                    "diagnostic": diagnostic,
                }, path)
                raise ValueError(f"Invalid FastWAM chunk: {diagnostic}; saved {path}")
            # Preserve all 32 predicted steps; State2 selects a prefix capped at 30.
            # Only this copy is converted to executed units for state scheduling.
            physical = self.postprocessor(normalized.clone()).detach().float().cpu().numpy()[0]
            self.normalized, self.physical = normalized, physical
            self.decision = self.scheduler.select_horizon(physical)
            self.index = 0
            self.stream.write(json.dumps({
                "kind": "decision", "episode": self.episode,
                **asdict(self.decision), "inference_s": time.perf_counter() - start,
            }) + "\n")
        self.awaiting_step = True
        # LeRobot's ordinary postprocessor handles execution exactly once.
        return self.normalized[:, self.index]

    def after_step(self, physical_action, *, done=False):
        if not self.awaiting_step or self.decision is None:
            raise RuntimeError("Simulator step has no corresponding State2 action")
        action = np.asarray(physical_action, dtype=float)
        if action.shape != (7,) or not np.isfinite(action).all():
            raise ValueError("Simulator action must be a finite seven-dimensional vector")
        if not np.allclose(action, self.physical[self.index], atol=1e-5, rtol=1e-5):
            raise ValueError("State2 scheduling units differ from the action sent to LIBERO")
        replan = self.scheduler.commit(action[None], self.decision)
        self.index += 1
        self.awaiting_step = False
        if done or replan or self.index >= self.decision.horizon:
            if self.scheduler.has_pending_decision:
                self.scheduler.discard(self.decision)
            self.decision = None


def attach_state2(policy, postprocessor, config, calibration_store, context):
    controller = State2FastWAMController(policy, postprocessor, config, calibration_store, context)
    original_reset = policy.reset

    def reset():
        original_reset()
        controller.reset()

    policy.reset = reset
    policy.select_action = controller.select_action
    reset()
    return controller
