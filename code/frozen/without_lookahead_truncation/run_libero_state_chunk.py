#!/usr/bin/env python3
"""Evaluate the local LeRobot PI0 checkpoint with the state chunk scheduler."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import tempfile
import time

# This host does not expose /dev/dri/renderD* to the current account.  GLX via
# xvfb-run is therefore the safe default; callers can override both variables.
os.environ.setdefault("MUJOCO_GL", "glx")
os.environ.setdefault("PYOPENGL_PLATFORM", "glx")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np


def write_json_atomic(path: Path, value) -> None:
    """Keep the previous resumable result intact if writing the next one fails."""
    fd, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
        os.replace(temporary_name, path)
    finally:
        if os.path.exists(temporary_name):
            os.unlink(temporary_name)


ROOT = Path(__file__).resolve().parent
DEFAULT_CHECKPOINT = ROOT / "checkpoints" / "pi0_libero_finetuned_v044"
DEFAULT_STATE_PROJECT = ROOT.parent / "state" / "state"
DEFAULT_CALIBRATION = DEFAULT_STATE_PROJECT / "cache" / "libero_calibration"
DEFAULT_TOKENIZER_MODEL = ROOT / "tokenizer" / "paligemma" / "tokenizer.model"
SUITE_MAX_STEPS = {
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
}


def load_state_chunk(state_project: Path):
    source = state_project.expanduser().resolve() / "src"
    if not (source / "state_chunk" / "__init__.py").is_file():
        raise FileNotFoundError(f"state-action-chunk source not found: {source}")
    sys.path.insert(0, str(source))
    from state_chunk import Calibration, CartesianDecoder, Scheduler, SchedulerConfig

    return Calibration, CartesianDecoder, Scheduler, SchedulerConfig


def task_calibration(calibration_root: Path, task_language: str, calibration_type):
    manifest_path = calibration_root / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    for item in manifest["tasks"]:
        if item["task"] == task_language:
            path = calibration_root / item["calibration_path"]
            return calibration_type.load(path), path
    raise ValueError(f"No state-chunk calibration found for task: {task_language}")


def axis_angle(quaternion: np.ndarray) -> np.ndarray:
    quaternion = np.asarray(quaternion, dtype=np.float32)
    w = np.clip(quaternion[3], -1.0, 1.0)
    denominator = np.sqrt(max(0.0, 1.0 - float(w * w)))
    if denominator <= 1e-10:
        return np.zeros(3, dtype=np.float32)
    return quaternion[:3] * (2.0 * np.arccos(w) / denominator)


def policy_observation(observation: dict, task: str) -> dict:
    import torch

    def image(source: str) -> torch.Tensor:
        # Match LeRobot's LiberoProcessorStep: rotate simulator frames by 180 degrees.
        array = np.ascontiguousarray(observation[source][::-1, ::-1])
        return torch.from_numpy(array).permute(2, 0, 1).float().div_(255.0)

    state = np.concatenate(
        (
            np.asarray(observation["robot0_eef_pos"]),
            axis_angle(observation["robot0_eef_quat"]),
            np.asarray(observation["robot0_gripper_qpos"]),
        )
    ).astype(np.float32)
    return {
        "observation.images.image": image("agentview_image"),
        "observation.images.image2": image("robot0_eye_in_hand_image"),
        "observation.state": torch.from_numpy(state),
        "task": task,
    }


class TraceLogger:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._stream = path.open("w", buffering=1)

    def write(self, record: dict) -> None:
        self._stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")

    def close(self) -> None:
        self._stream.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run LeRobot PI0 on LIBERO with configurable state-based action chunking."
    )
    parser.add_argument("--suite", choices=tuple(SUITE_MAX_STEPS), default="libero_spatial")
    parser.add_argument("--task-id", type=int, default=0, help="Zero-based task index in the suite")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--max-steps", type=int, help="Override the suite episode limit")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--tokenizer-model", type=Path, default=DEFAULT_TOKENIZER_MODEL)
    parser.add_argument("--state-project", type=Path, default=DEFAULT_STATE_PROJECT)
    parser.add_argument("--calibration-root", type=Path, default=DEFAULT_CALIBRATION)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "state_chunk")
    parser.add_argument(
        "--summary-only",
        action="store_true",
        help="Only save summary.json with success rate and executed chunk lengths",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume a summary-only run from the episodes already stored in summary.json",
    )
    parser.add_argument(
        "--fixed-chunk",
        action="store_true",
        help="Baseline: execute a fixed prefix instead of state scheduling",
    )
    parser.add_argument(
        "--pace",
        action="store_true",
        help="Use PACE on integrated LIBERO delta actions with task demo calibration",
    )
    parser.add_argument("--pace-source", type=Path, help="PACE package src directory")
    parser.add_argument("--pace-demos-root", type=Path, help="Local LIBERO demo archive directory")
    parser.add_argument("--pace-threshold", type=float, help="Override demo-calibrated PACE threshold")
    parser.add_argument("--pace-fps", type=float, default=20.0)
    parser.add_argument("--pace-max-horizon", type=int, default=50)
    parser.add_argument(
        "--fixed-chunk-length",
        type=int,
        default=50,
        help="Number of predicted actions to execute with --fixed-chunk (default: 50)",
    )
    parser.add_argument("--coarse-horizon", type=int, default=45)
    parser.add_argument(
        "--first-chunk-length", type=int, default=None,
        help="Execute this many actions in each episode's first chunk, keeping state updates and detection active",
    )
    parser.add_argument(
        "--first-chunk-max-length", type=int, default=None,
        help="Cap the first executed chunk while retaining predictive and runtime truncation",
    )
    parser.add_argument("--fine-horizon-max", type=int, default=10)
    parser.add_argument("--adaptive-horizon-high", type=int, default=None)
    parser.add_argument("--transition-fine-horizon", type=int, default=None)
    parser.add_argument("--transition-coarse-horizon", type=int, default=None)
    parser.add_argument("--minimum-execution-length", type=int, default=2)
    parser.add_argument("--enter-confirm", type=int, default=2)
    parser.add_argument("--exit-confirm", type=int, default=2)
    parser.add_argument("--enter-ratio", type=float, default=0.75)
    parser.add_argument("--exit-ratio", type=float, default=1.20)
    parser.add_argument("--alpha-fast", type=float, default=None, help="Override the fast speed EWMA coefficient")
    parser.add_argument("--alpha-slow", type=float, default=None, help="Override the slow speed EWMA coefficient")
    parser.add_argument(
        "--horizon-smoothing",
        type=float,
        default=None,
        help="State2 beta; omitted uses the current experiment's recorded beta or State2 default",
    )
    horizon_change = parser.add_mutually_exclusive_group()
    horizon_change.add_argument(
        "--max-horizon-change",
        type=int,
        default=None,
        help="Maximum change between consecutive adaptive horizons; omitted uses the State project default",
    )
    horizon_change.add_argument(
        "--no-max-horizon-change",
        action="store_true",
        help="Disable the limit on changes between consecutive adaptive horizons",
    )
    parser.add_argument("--warmup-queries", type=int, default=1)
    parser.add_argument(
        "--cycle-init-states",
        action="store_true",
        help="Cycle through the available LIBERO initial states when episodes exceed their count",
    )
    parser.add_argument("--single-ewma-alpha", type=float, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Fast path for batch restarts: skip completed summary-only tasks before
    # importing torch/transformers or touching the GPU.
    if args.resume and args.summary_only:
        early_summary_path = args.output_dir.expanduser().resolve() / "summary.json"
        if early_summary_path.is_file():
            early_summary = json.loads(early_summary_path.read_text())
            if early_summary.get("first_chunk_length") != args.first_chunk_length:
                raise ValueError(f"Existing summary uses a different first chunk length: {early_summary_path}")
            if early_summary.get("first_chunk_max_length") != args.first_chunk_max_length:
                raise ValueError(f"Existing summary uses a different first chunk cap: {early_summary_path}")
            if early_summary.get("seed") != args.seed or early_summary.get("checkpoint") != str(args.checkpoint.expanduser().resolve()):
                raise ValueError(f"Existing summary uses a different seed or checkpoint: {early_summary_path}")
            if (early_summary.get("suite"), early_summary.get("task_id")) != (
                args.suite,
                args.task_id,
            ):
                raise ValueError(
                    f"Existing summary belongs to a different task: {early_summary_path}"
                )
            expected_kind = "pace" if args.pace else (
                f"fixed_{args.fixed_chunk_length}" if args.fixed_chunk else None
            )
            saved_kind = early_summary.get("strategy")
            if expected_kind is not None and saved_kind != expected_kind:
                raise ValueError(f"Existing summary uses {saved_kind}, expected {expected_kind}")
            if expected_kind is None and (saved_kind == "pace" or str(saved_kind).startswith("fixed_")):
                raise ValueError(f"Existing summary uses {saved_kind}, expected state scheduling")
            if expected_kind is None:
                for name in ("alpha_fast", "alpha_slow"):
                    value = getattr(args, name)
                    if value is not None and (early_summary.get("scheduler") or {}).get(name) != value:
                        raise ValueError(f"Existing summary uses a different {name}: {early_summary_path}")
            if args.pace:
                saved_pace = early_summary.get("pace") or {}
                if (saved_pace.get("config") or {}).get("fps") != args.pace_fps or saved_pace.get("max_horizon") != args.pace_max_horizon:
                    raise ValueError(f"Existing summary uses different PACE settings: {early_summary_path}")
                if args.pace_threshold is not None and saved_pace.get("threshold") != args.pace_threshold:
                    raise ValueError(f"Existing summary uses a different PACE threshold: {early_summary_path}")
                if early_summary.get("seed") != args.seed or early_summary.get("checkpoint") != str(args.checkpoint.expanduser().resolve()):
                    raise ValueError(f"Existing summary uses a different seed or checkpoint: {early_summary_path}")
            early_results = early_summary.get("episode_results")
            if (
                isinstance(early_results, list)
                and early_summary.get("episodes") == args.episodes
                and len(early_results) == args.episodes
                and [item.get("episode") for item in early_results] == list(range(args.episodes))
            ):
                successes = sum(item["success"] for item in early_results)
                print(
                    f"[resume] {args.suite}/task_{args.task_id:02d}: already complete "
                    f"({successes}/{args.episodes}), skipping",
                    flush=True,
                )
                return

    # Keep --help and argument validation lightweight on shared filesystems.
    import torch

    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.pi0 import PI0Policy
    from transformers import GemmaTokenizer

    if args.episodes < 1:
        raise ValueError("--episodes must be positive")
    if not 1 <= args.fixed_chunk_length <= 50:
        raise ValueError("--fixed-chunk-length must be in [1, 50]")
    if not args.fixed_chunk and args.fixed_chunk_length != 50:
        raise ValueError("--fixed-chunk-length requires --fixed-chunk")
    if args.pace and args.fixed_chunk:
        raise ValueError("--pace and --fixed-chunk are mutually exclusive")
    if args.pace_threshold is not None and not args.pace:
        raise ValueError("--pace-threshold requires --pace")
    if not 1 <= args.pace_max_horizon <= 50:
        raise ValueError("--pace-max-horizon must be in [1, 50]")
    if args.resume and not args.summary_only:
        raise ValueError("--resume currently requires --summary-only")
    if args.first_chunk_length is not None:
        if args.fixed_chunk or args.pace:
            raise ValueError("--first-chunk-length requires state scheduling")
        if not 1 <= args.first_chunk_length <= min(50, args.coarse_horizon):
            raise ValueError("--first-chunk-length must fit the configured execution horizon")
    if args.first_chunk_max_length is not None:
        if args.fixed_chunk or args.pace or args.first_chunk_length is not None:
            raise ValueError("--first-chunk-max-length requires state scheduling without a fixed first chunk")
        if not 1 <= args.first_chunk_max_length <= min(50, args.coarse_horizon):
            raise ValueError("--first-chunk-max-length must fit the configured execution horizon")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false")

    checkpoint = args.checkpoint.expanduser().resolve()
    if not (checkpoint / "model.safetensors").is_file():
        raise FileNotFoundError(f"Checkpoint is incomplete: {checkpoint}")
    tokenizer_model = args.tokenizer_model.expanduser().resolve()
    if not tokenizer_model.is_file():
        raise FileNotFoundError(f"PaliGemma tokenizer model is missing: {tokenizer_model}")

    pace_config = pace_selector = pace_calibrator = None
    pace_calibration = pace_demo_path = None
    if args.pace:
        from pace_libero import DEFAULT_DEMOS, DEFAULT_PACE_SOURCE, load_pace

        PaceConfig, pace_selector, pace_calibrator = load_pace(
            args.pace_source or DEFAULT_PACE_SOURCE
        )
        pace_config = PaceConfig(fps=args.pace_fps)
    else:
        Calibration, CartesianDecoder, Scheduler, SchedulerConfig = load_state_chunk(args.state_project)
    scheduler_config = None
    minimum_execution_steps = None
    if not args.pace:
        # PI0 predicts 50 actions per query, but State executes at most 45 actions
        # in coarse mode and at most 10 actions in fine mode before replanning.
        scheduler_kwargs = dict(
            native_horizon=args.coarse_horizon,
            h_min=args.minimum_execution_length,
            fine_horizon_max=args.fine_horizon_max,
            enter_ratio=args.enter_ratio,
            enter_confirm=args.enter_confirm,
            exit_ratio=args.exit_ratio,
            exit_confirm=args.exit_confirm,
            warmup_queries=args.warmup_queries,
        )
        if "horizon_smoothing" in SchedulerConfig.__dataclass_fields__:
            beta = args.horizon_smoothing
            if beta is None:
                # A batch script starts a fresh Python process for every task.
                # Preserve the beta recorded by earlier tasks in the same run.
                experiment_dir = args.output_dir.expanduser().resolve().parent.parent
                for prior_path in sorted(experiment_dir.glob("libero_*/task_*/summary.json")):
                    prior = json.loads(prior_path.read_text())
                    prior_beta = (prior.get("scheduler") or {}).get("horizon_smoothing")
                    if prior_beta is not None:
                        beta = prior_beta
                        break
            if beta is not None:
                scheduler_kwargs["horizon_smoothing"] = beta
        if args.no_max_horizon_change or args.max_horizon_change is not None:
            if "max_horizon_change" not in SchedulerConfig.__dataclass_fields__:
                raise ValueError("Selected State project does not support max_horizon_change")
            scheduler_kwargs["max_horizon_change"] = (
                None if args.no_max_horizon_change else args.max_horizon_change
            )
        for field_name, value in (
            ("alpha", args.single_ewma_alpha),
            ("alpha_fast", args.alpha_fast),
            ("alpha_slow", args.alpha_slow),
            ("adaptive_horizon_high", args.adaptive_horizon_high),
            ("transition_fine_horizon", args.transition_fine_horizon),
            ("transition_coarse_horizon", args.transition_coarse_horizon),
        ):
            if value is not None:
                if field_name not in SchedulerConfig.__dataclass_fields__:
                    raise ValueError(f"Selected State project does not support {field_name}")
                scheduler_kwargs[field_name] = value
        scheduler_config = SchedulerConfig(**scheduler_kwargs)
        minimum_execution_steps = getattr(
            scheduler_config,
            "minimum_execution_steps",
            scheduler_config.h_min,
        )
        expected_horizons = (
            args.coarse_horizon,
            min(args.coarse_horizon, args.fine_horizon_max),
        )
        if scheduler_config.horizons(50) != expected_horizons:
            raise RuntimeError(
                f"Unexpected state scheduler horizons: {scheduler_config.horizons(50)} "
                f"!= {expected_horizons}"
            )


    # Instantiate the local tokenizer and normalization pipeline before the 7 GB model.
    config = PreTrainedConfig.from_pretrained(checkpoint)
    config.device = args.device
    config.compile_model = False
    config.gradient_checkpointing = False
    tokenizer = GemmaTokenizer(vocab_file=str(tokenizer_model))
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=config,
        pretrained_path=checkpoint,
        dataset_stats=None,
        preprocessor_overrides={
            "tokenizer_processor": {"tokenizer": tokenizer},
            "device_processor": {"device": args.device},
        },
    )

    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    suite = benchmark.get_benchmark_dict()[args.suite]()
    if not 0 <= args.task_id < suite.n_tasks:
        raise ValueError(f"--task-id must be in [0, {suite.n_tasks - 1}]")
    task = suite.get_task(args.task_id)
    calibration = calibration_path = None
    if args.pace:
        from pace_libero import DEFAULT_DEMOS, calibrate_task

        if args.pace_threshold is None:
            pace_calibration, pace_demo_path = calibrate_task(
                args.pace_demos_root or DEFAULT_DEMOS,
                args.suite,
                task.name,
                pace_config,
                pace_calibrator,
            )
            pace_threshold = pace_calibration["threshold"]
        else:
            pace_threshold = args.pace_threshold
        if not np.isfinite(pace_threshold) or pace_threshold <= 0:
            raise ValueError("PACE threshold must be finite and positive")
    elif not args.fixed_chunk:
        calibration, calibration_path = task_calibration(
            args.calibration_root.expanduser().resolve(), task.language, Calibration
        )
        if calibration.decoder_signature is None or calibration.decoder_signature["representation"] != "delta":
            raise ValueError("LIBERO requires a delta-action state-chunk calibration")

    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    results = []
    start_episode = 0
    summary_path = output_dir / "summary.json"
    if args.resume and summary_path.is_file():
        saved_summary = json.loads(summary_path.read_text())
        identity = (saved_summary.get("suite"), saved_summary.get("task_id"), saved_summary.get("task"))
        expected_identity = (args.suite, args.task_id, task.language)
        if identity != expected_identity:
            raise ValueError(
                f"Existing summary belongs to {identity}, expected {expected_identity}; use another output directory"
            )
        if args.pace and (saved_summary.get("seed") != args.seed or saved_summary.get("checkpoint") != str(checkpoint)):
            raise ValueError(f"Existing summary uses a different seed or checkpoint: {summary_path}")
        results = saved_summary.get("episode_results")
        if not isinstance(results, list) or saved_summary.get("episodes") != len(results):
            raise ValueError(f"Invalid or inconsistent resume summary: {summary_path}")
        if [item.get("episode") for item in results] != list(range(len(results))):
            raise ValueError(f"Resume summary has non-contiguous episode indices: {summary_path}")
        if len(results) > args.episodes:
            raise ValueError(
                f"Resume summary already contains {len(results)} episodes, exceeding --episodes={args.episodes}"
            )
        start_episode = len(results)
        print(f"[resume] {args.suite}/task_{args.task_id:02d}: {start_episode}/{args.episodes}", flush=True)
        if start_episode == args.episodes:
            successes = sum(item["success"] for item in results)
            print(f"complete: success={successes}/{len(results)} results={summary_path}", flush=True)
            return
    if args.pace:
        strategy = "pace"
    elif args.fixed_chunk:
        strategy = f"fixed_{args.fixed_chunk_length}"
    elif getattr(scheduler_config, "strategy_name", None):
        strategy = scheduler_config.strategy_name
    elif hasattr(scheduler_config, "transition_fine_horizon"):
        strategy = (
            f"state2_1_adaptive_{scheduler_config.adaptive_horizon_low}"
            f"_{scheduler_config.adaptive_horizon_high}"
            f"_min{args.minimum_execution_length}"
            f"_enter{scheduler_config.transition_fine_horizon}"
            f"_exit{scheduler_config.transition_coarse_horizon}"
        )
    elif hasattr(scheduler_config, "adaptive_horizon_low"):
        strategy = (
            f"state2_adaptive_{scheduler_config.adaptive_horizon_low}"
            f"_{scheduler_config.adaptive_horizon_high}"
            f"_min{args.minimum_execution_length}"
        )
    else:
        strategy = (
            f"state_chunk_{args.coarse_horizon}_{args.fine_horizon_max}"
            f"_min{args.minimum_execution_length}"
        )
    run_config = {
        "checkpoint": str(checkpoint),
        "suite": args.suite,
        "task_id": args.task_id,
        "task": task.language,
        "episodes": args.episodes,
        "max_steps": args.max_steps or SUITE_MAX_STEPS[args.suite],
        "seed": args.seed,
        "device": args.device,
        "tokenizer_model": str(tokenizer_model),
        "strategy": strategy,
        "fixed_chunk_length": args.fixed_chunk_length if args.fixed_chunk else None,
        "first_chunk_length": args.first_chunk_length, "first_chunk_max_length": args.first_chunk_max_length,
        "scheduler": None if args.fixed_chunk or args.pace else asdict(scheduler_config),
        "calibration": None if calibration_path is None else str(calibration_path),
        "pace": (
            {
                "threshold": pace_threshold,
                "config": asdict(pace_config),
                "max_horizon": args.pace_max_horizon,
                "demonstrations": None if pace_demo_path is None else str(pace_demo_path),
                "calibration": pace_calibration,
                "signal": "cumulative_delta_xyz_axis_angle",
            }
            if args.pace else None
        ),
        "cycle_init_states": args.cycle_init_states,
    }
    if args.resume and summary_path.is_file():
        if saved_summary.get("first_chunk_length") != args.first_chunk_length:
            raise ValueError(f"Existing summary uses a different first chunk length: {summary_path}")
        if saved_summary.get("first_chunk_max_length") != args.first_chunk_max_length:
            raise ValueError(f"Existing summary uses a different first chunk cap: {summary_path}")
        if saved_summary.get("seed") != args.seed or saved_summary.get("checkpoint") != str(checkpoint):
            raise ValueError(f"Existing summary uses a different seed or checkpoint: {summary_path}")
        if saved_summary.get("strategy") != strategy or saved_summary.get("pace") != run_config["pace"]:
            raise ValueError(f"Existing summary uses different scheduling settings: {summary_path}")
        if not args.fixed_chunk and not args.pace and saved_summary.get("scheduler") != asdict(scheduler_config):
            raise ValueError(f"Existing summary uses a different scheduler configuration: {summary_path}")
    if not args.summary_only:
        (output_dir / "run_config.json").write_text(
            json.dumps(run_config, indent=2, ensure_ascii=False) + "\n"
        )

    print(f"[model] loading {checkpoint} on {args.device}", flush=True)
    policy = PI0Policy.from_pretrained(checkpoint, config=config).eval()
    print("[model] loaded", flush=True)

    initial_states = torch.load(
        Path(get_libero_path("init_states")) / task.problem_folder / task.init_states_file,
        weights_only=False,
    )
    if args.episodes > len(initial_states) and not args.cycle_init_states:
        raise ValueError(
            f"Only {len(initial_states)} initial states are available; "
            "pass --cycle-init-states to reuse them"
        )
    env = OffScreenRenderEnv(
        bddl_file_name=str(
            Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
        ),
        camera_heights=256,
        camera_widths=256,
    )
    env.seed(args.seed)

    max_steps = args.max_steps or SUITE_MAX_STEPS[args.suite]
    try:
        for episode in range(start_episode, args.episodes):
            episode_seed = args.seed + episode
            torch.manual_seed(episode_seed)
            if args.device == "cuda":
                torch.cuda.manual_seed_all(episode_seed)
            policy.reset()

            env.reset()
            init_state_index = episode % len(initial_states)
            observation = env.set_init_state(initial_states[init_state_index])
            for _ in range(10):
                observation, _, _, _ = env.step([0.0] * 6 + [-1.0])

            trace = None if args.summary_only else TraceLogger(output_dir / f"episode_{episode:03d}.jsonl")
            scheduler = None
            if not args.fixed_chunk and not args.pace:
                signature = calibration.decoder_signature
                decoder = CartesianDecoder(
                    "delta",
                    dt=signature["dt"],
                    translation_indices=tuple(signature["translation_indices"]),
                )
                scheduler = Scheduler(
                    calibration,
                    decoder=decoder,
                    config=scheduler_config,
                    logger=trace,
                )
                if trace is not None:
                    trace.write(
                        {
                            "kind": "metadata",
                            "strategy": strategy,
                            "calibration": asdict(calibration),
                            "config": asdict(scheduler_config),
                        }
                    )

            steps = chunks = 0
            success = False
            selected_lengths: list[int] = []
            executed_lengths: list[int] = []
            inference_seconds = 0.0
            started = time.monotonic()
            while steps < max_steps and not success:
                batch = preprocessor(policy_observation(observation, task.language))
                infer_started = time.monotonic()
                with torch.inference_mode():
                    normalized = policy.predict_action_chunk(batch)
                    actions = postprocessor(normalized).squeeze(0).numpy()
                inference_seconds += time.monotonic() - infer_started
                if actions.shape != (50, 7):
                    raise RuntimeError(f"Unexpected PI0 action chunk shape: {actions.shape}")
                if not np.isfinite(actions).all():
                    finite_inputs = {
                        key: bool(torch.isfinite(value).all().item())
                        for key, value in batch.items()
                        if torch.is_tensor(value)
                    }
                    print(
                        f"[error] non-finite PI0 actions: "
                        f"normalized_finite={bool(torch.isfinite(normalized).all().item())} "
                        f"finite_inputs={finite_inputs} "
                        f"nonfinite_actions={int((~np.isfinite(actions)).sum())}",
                        flush=True,
                    )
                    raise ValueError("PI0 produced non-finite actions")

                fixed_first = chunks == 0 and args.first_chunk_length is not None
                if fixed_first:
                    decision = scheduler.select_horizon(actions, fixed_horizon=args.first_chunk_length)
                elif chunks == 0 and args.first_chunk_max_length is not None:
                    decision = scheduler.select_horizon(actions, max_horizon=args.first_chunk_max_length)
                else:
                    decision = None if scheduler is None else scheduler.select_horizon(actions)
                if args.pace:
                    from pace_libero import select_libero_horizon

                    horizon = select_libero_horizon(
                        actions, pace_threshold, pace_config, pace_selector, args.pace_max_horizon
                    )
                    if trace is not None:
                        trace.write({
                            "kind": "pace_decision",
                            "step": steps,
                            "horizon": horizon,
                            "threshold": pace_threshold,
                        })
                else:
                    horizon = args.fixed_chunk_length if decision is None else decision.horizon
                selected_lengths.append(horizon)
                committed = 0
                replan_requested = False
                try:
                    for action in actions[:horizon]:
                        if steps >= max_steps:
                            break
                        observation, _, done, _ = env.step(action.tolist())
                        if scheduler is not None:
                            replan_requested |= scheduler.commit(action[None, :], decision)
                        steps += 1
                        committed += 1
                        success = bool(done)
                        if success:
                            break
                        if replan_requested and committed >= minimum_execution_steps and not fixed_first:
                            break
                finally:
                    if scheduler is not None and scheduler.has_pending_decision:
                        scheduler.discard(decision)
                if committed:
                    chunks += 1
                    executed_lengths.append(committed)
                print(
                    f"[episode {episode + 1}/{args.episodes}] step={steps}/{max_steps} "
                    f"mode={strategy if scheduler is None else scheduler.state.mode} "
                    f"chunk={committed} success={success}",
                    flush=True,
                )

            if trace is not None:
                trace.close()
            elapsed_seconds = time.monotonic() - started
            if args.summary_only:
                result = {
                    "episode": episode,
                    "success": success,
                    "steps": steps,
                    "chunks": chunks,
                    "chunk_lengths": executed_lengths,
                    "first_chunk_selected_length": selected_lengths[0] if selected_lengths else None,
                    "inference_seconds": inference_seconds,
                    "elapsed_seconds": elapsed_seconds,
                    "completed_at_utc": datetime.now(timezone.utc).isoformat(),
                }
            else:
                result = {
                    "episode": episode,
                    "success": success,
                    "steps": steps,
                    "chunks": chunks,
                    "average_chunk_length": steps / chunks if chunks else None,
                    "selected_chunk_lengths": selected_lengths,
                    "executed_chunk_lengths": executed_lengths,
                    "inference_seconds": inference_seconds,
                    "elapsed_seconds": elapsed_seconds,
                }
            results.append(result)
            if args.summary_only:
                all_chunk_lengths = [length for item in results for length in item["chunk_lengths"]]
                summary = {
                    "checkpoint": str(checkpoint),
                    "seed": args.seed,
                    "max_steps": max_steps,
                    "suite": args.suite,
                    "task_id": args.task_id,
                    "task": task.language,
                    "strategy": strategy,
                    "fixed_chunk_length": args.fixed_chunk_length if args.fixed_chunk else None,
                    "first_chunk_length": args.first_chunk_length, "first_chunk_max_length": args.first_chunk_max_length,
                    "scheduler": None if args.fixed_chunk or args.pace else asdict(scheduler_config),
                    "pace": run_config["pace"],
                    "cycle_init_states": args.cycle_init_states,
                    "available_init_states": len(initial_states),
                    "episodes": len(results),
                    "successes": sum(item["success"] for item in results),
                    "success_rate": sum(item["success"] for item in results) / len(results),
                    "executed_steps": sum(all_chunk_lengths),
                    "policy_inference_count": len(all_chunk_lengths),
                    "average_chunk_length": (
                        sum(all_chunk_lengths) / len(all_chunk_lengths) if all_chunk_lengths else None
                    ),
                    "elapsed_seconds": sum(item.get("elapsed_seconds", 0.0) for item in results),
                    "inference_seconds": sum(item.get("inference_seconds", 0.0) for item in results),
                    "timing_recorded_episodes": sum("elapsed_seconds" in item for item in results),
                    "completed_at_utc": results[-1].get("completed_at_utc"),
                    "chunk_lengths": all_chunk_lengths,
                    "episode_results": results,
                }
                write_json_atomic(output_dir / "summary.json", summary)
            else:
                write_json_atomic(output_dir / "episodes.json", results)
    finally:
        env.close()

    successes = sum(item["success"] for item in results)
    print(
        f"complete: success={successes}/{len(results)} "
        f"results={output_dir / ('summary.json' if args.summary_only else 'episodes.json')}",
        flush=True,
    )


if __name__ == "__main__":
    # A configured experiment can continue all pending tasks with one resident model.
    _resident_config = None
    if "--output-dir" in sys.argv:
        _task_dir = Path(sys.argv[sys.argv.index("--output-dir") + 1]).expanduser().resolve()
        _resident_config = _task_dir.parents[1] / "resident_config.json"
    if _resident_config is not None and _resident_config.is_file():
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
        from resident import run as _run_resident
        _run_resident(main, __file__, _resident_config)
    else:
        main()
