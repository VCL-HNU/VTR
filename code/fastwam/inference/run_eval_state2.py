"""Run all LIBERO tasks with resident FastWAM and State2 scheduling."""

from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import shutil
import torch
from unittest.mock import patch
from safetensors.torch import load_model
from transformers.initialization import no_init_weights

import run_eval_persistent
from state2_fastwam import CalibrationStore, attach_state2, requested_config
from lerobot.configs import parser
from lerobot.configs.eval import EvalPipelineConfig
from lerobot.envs.libero import LiberoEnv
from lerobot.policies.factory import make_pre_post_processors
from lerobot.scripts import lerobot_eval
from lerobot.policies.fastwam.modeling_fastwam import FastWAMPolicy, _input_image_from_batch


@parser.wrap()
def main(cfg: EvalPipelineConfig):
    from libero.libero import benchmark

    # CPU text encoding and initialization share this host with other jobs.
    # Bound thread count to avoid oversubscribing tiny operations across cores.
    torch.set_num_threads(4)

    root = Path(cfg.output_dir)
    root.mkdir(parents=True, exist_ok=True)
    config = requested_config()
    source = Path("/mnt/disk/TaoKeyu/state/state/cache/libero_calibration")
    scheduler_path = Path("/mnt/disk/TaoKeyu/state2/src/state_chunk/scheduler.py")
    identity = {
        "strategy": "state2", "scheduler": asdict(config), "action_offset": 0,
        "action_smoothing": False, "calibration_source": str(source),
        "scheduler_sha256": hashlib.sha256(scheduler_path.read_bytes()).hexdigest(),
        "calibration_manifest_sha256": hashlib.sha256((source / "manifest.json").read_bytes()).hexdigest(),
    }
    identity_path = root / "state2_config.json"
    if identity_path.exists() and json.loads(identity_path.read_text()) != identity:
        raise ValueError("State2 configuration changed; use a separate result directory")
    if not identity_path.exists():
        if (root / "run_config.json").exists():
            raise ValueError("Output directory belongs to another evaluation")
        shutil.copytree(source, root / "calibration", dirs_exist_ok=True)
        identity_path.write_text(json.dumps(identity, indent=2) + "\n")
    store = CalibrationStore(root / "calibration")
    tasks = {}
    for suite_name in run_eval_persistent.SUITES:
        suite = benchmark.get_benchmark_dict()[suite_name]()
        for task_id in range(10):
            language = suite.get_task(task_id).language
            store.load(language)  # validate all 40 calibrations before loading the model
            tasks[(suite_name, task_id)] = language

    controller = None
    original_factory, original_step = lerobot_eval.make_policy, LiberoEnv.step

    def context():
        return cfg.output_dir, tasks[(cfg.env.task, cfg.env.task_ids[0])]

    def make_policy(**kwargs):
        nonlocal controller
        def strict_load(cls, model, model_file, map_location, strict):
            load_model(model, model_file, strict=True, device="cpu")
            return model

        # Every registered parameter must come from the checkpoint. Avoid
        # initializing billions of random values which are immediately replaced.
        with no_init_weights(), patch.object(FastWAMPolicy, "_load_as_safetensor", classmethod(strict_load)):
            policy = original_factory(**kwargs)
        print("Pretrained parameters loaded with strict=True", flush=True)
        replay_path = root / "libero_spatial/task_0/first_observation.pt"
        if replay_path.exists():
            replay = torch.load(replay_path, map_location="cpu", weights_only=False)
            replay = {key: value.to(policy.config.device) if isinstance(value, torch.Tensor) else value
                      for key, value in replay.items()}
            with torch.inference_mode():
                image = _input_image_from_batch(replay, policy.config).to(dtype=policy.config.dtype)
                latent = policy.model._encode_input_image_latents_tensor(image)
                print(f"Preflight actual VAE: nonfinite={int((~torch.isfinite(latent)).sum())}", flush=True)
            if not torch.isfinite(latent).all():
                raise ValueError("Startup VAE validation failed in actual model")
            with torch.inference_mode():
                predicted = policy.predict_action_chunk(replay)
            print(f"Preflight actual action: shape={tuple(predicted.shape)}, nonfinite={int((~torch.isfinite(predicted)).sum())}", flush=True)
            if not torch.isfinite(predicted).all():
                raise ValueError("Startup action validation failed in actual model")
        _, postprocessor = make_pre_post_processors(
            policy_cfg=policy.config, pretrained_path=policy.config.pretrained_path
        )
        controller = attach_state2(policy, postprocessor, config, store, context)
        print("FastWAM State2 attached: minimum=5, normal=10..30, enter=0.75/3, exit=1.2/4, no horizon smoothing or rate limit", flush=True)
        return policy

    def step(env, action):
        result = original_step(env, action)
        if controller is not None:
            controller.after_step(action, done=bool(result[2] or result[3]))
        return result

    lerobot_eval.make_policy, LiberoEnv.step = make_policy, step
    try:
        run_eval_persistent.main.__wrapped__(cfg)
    finally:
        if controller is not None:
            controller.reset()
        lerobot_eval.make_policy, LiberoEnv.step = original_factory, original_step


if __name__ == "__main__":
    main()
