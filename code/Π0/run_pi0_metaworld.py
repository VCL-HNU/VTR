#!/usr/bin/env python3
"""Validate a LeRobot PI0 checkpoint and evaluate it in MetaWorld."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parent
LEROBOT_ROOT = ROOT / "lerobot"
LEROBOT_EVAL = ROOT / ".conda" / "bin" / "lerobot-eval"
ENV_IMAGE_KEY = "observation.image"
ENV_STATE_KEY = "observation.state"
ACTION_KEY = "action"


def feature_shape(config: dict, section: str, key: str) -> tuple[int, ...] | None:
    feature = config.get(section, {}).get(key)
    if feature is None:
        return None
    return tuple(feature["shape"])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "checkpoint",
        type=Path,
        help="Policy directory, step checkpoint, or training output directory",
    )
    parser.add_argument("--task", default="push-v3", help="MetaWorld v3 task or difficulty split")
    parser.add_argument("--gpu", default="1", help="CUDA device index exposed to the evaluator")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--dry-run", action="store_true", help="Validate and print the command only")
    parser.add_argument(
        "--render-backend",
        choices=("glfw", "egl"),
        default="glfw",
        help="glfw uses xvfb-run and is the working headless backend on this host",
    )
    parser.add_argument(
        "--allow-incompatible-features",
        action="store_true",
        help="Run even when checkpoint state/action dimensions are not MetaWorld's 4D interface",
    )
    args, extra_args = parser.parse_known_args()
    args.extra_args = extra_args
    return args


def main() -> None:
    args = parse_args()
    checkpoint = args.checkpoint.expanduser().resolve()
    if (checkpoint / "checkpoints" / "last" / "pretrained_model").is_dir():
        checkpoint = (checkpoint / "checkpoints" / "last" / "pretrained_model").resolve()
    elif (checkpoint / "pretrained_model").is_dir():
        checkpoint = (checkpoint / "pretrained_model").resolve()
    config_path = checkpoint / "config.json"
    model_path = checkpoint / "model.safetensors"
    adapter_path = checkpoint / "adapter_model.safetensors"
    adapter_config_path = checkpoint / "adapter_config.json"
    is_adapter = adapter_path.is_file() and adapter_config_path.is_file()
    if not config_path.is_file() or not (model_path.is_file() or is_adapter):
        raise SystemExit(
            f"Invalid checkpoint: {checkpoint}\n"
            "Expected config.json plus either model.safetensors, or "
            "adapter_model.safetensors and adapter_config.json."
        )
    if is_adapter:
        adapter_config = json.loads(adapter_config_path.read_text())
        base_path = adapter_config.get("base_model_name_or_path")
        if not base_path:
            raise SystemExit("LoRA adapter_config.json has no base_model_name_or_path")
        if Path(base_path).is_absolute() and not (Path(base_path) / "model.safetensors").is_file():
            raise SystemExit(f"LoRA base model is missing: {base_path}")
    if not LEROBOT_EVAL.is_file():
        raise SystemExit(f"Missing evaluator: {LEROBOT_EVAL}")

    config = json.loads(config_path.read_text())
    if config.get("type") != "pi0":
        raise SystemExit(f"Expected a PI0 checkpoint, got type={config.get('type')!r}")

    state_shape = feature_shape(config, "input_features", ENV_STATE_KEY)
    action_shape = feature_shape(config, "output_features", ACTION_KEY)
    incompatible = []
    if state_shape != (4,):
        incompatible.append(f"{ENV_STATE_KEY}: checkpoint={state_shape}, MetaWorld=(4,)")
    if action_shape != (4,):
        incompatible.append(f"{ACTION_KEY}: checkpoint={action_shape}, MetaWorld=(4,)")
    if incompatible and not args.allow_incompatible_features:
        raise SystemExit(
            "Checkpoint is not compatible with the MetaWorld adapter:\n  - "
            + "\n  - ".join(incompatible)
            + "\nUse a MetaWorld-finetuned checkpoint. "
            "--allow-incompatible-features only bypasses this safety check; it does not convert action semantics."
        )

    visual_features = [
        key
        for key, value in config.get("input_features", {}).items()
        if value.get("type") == "VISUAL" and "empty_camera" not in key
    ]
    if not visual_features:
        raise SystemExit("Checkpoint has no non-empty visual input feature")
    rename_map = {} if ENV_IMAGE_KEY in visual_features else {ENV_IMAGE_KEY: visual_features[0]}

    if args.episodes < 1 or args.batch_size < 1 or args.batch_size > args.episodes:
        raise SystemExit("Require episodes >= batch-size >= 1")

    output_dir = args.output_dir
    if output_dir is None:
        checkpoint_name = checkpoint.parent.name if checkpoint.name == "pretrained_model" else checkpoint.name
        output_dir = ROOT / "outputs" / "metaworld" / f"{checkpoint_name}_{args.task}"
    output_dir = output_dir.expanduser().resolve()

    eval_command = [
        str(LEROBOT_EVAL),
        f"--policy.path={checkpoint}",
        "--policy.device=cuda",
        "--policy.compile_model=false",
        "--env.type=metaworld",
        f"--env.task={args.task}",
        "--env.obs_type=pixels_agent_pos",
        f"--eval.n_episodes={args.episodes}",
        f"--eval.batch_size={args.batch_size}",
        f"--seed={args.seed}",
        f"--output_dir={output_dir}",
        f"--rename_map={json.dumps(rename_map, separators=(',', ':'))}",
        *args.extra_args,
    ]
    if args.render_backend == "glfw":
        command = [
            "xvfb-run",
            "-a",
            "-s",
            "-screen 0 1280x1024x24",
            *eval_command,
        ]
    else:
        command = eval_command
    env = os.environ.copy()
    env.update(
        {
            "CUDA_VISIBLE_DEVICES": str(args.gpu),
            "MUJOCO_GL": args.render_backend,
            "TOKENIZERS_PARALLELISM": "false",
        }
    )

    print(f"Checkpoint: {checkpoint}")
    print(f"Format: {'LoRA adapter' if is_adapter else 'full model'}")
    print(f"Task: {args.task}")
    print(f"Feature mapping: {rename_map or 'none'}")
    print("Command:", " ".join(command))
    if args.dry_run:
        return
    subprocess.run(command, cwd=LEROBOT_ROOT, env=env, check=True)


if __name__ == "__main__":
    main()
