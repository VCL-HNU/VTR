"""Single-GPU PI0 fine-tuning and optional FastWAM fine-tuning using bundled APIs."""
import argparse
from copy import deepcopy
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import random
from types import SimpleNamespace


def make_pi0_processors(config, stats, tokenizer_path):
    from lerobot.processor import (AddBatchDimensionProcessorStep, DeviceProcessorStep,
                                  NormalizerProcessorStep, PolicyProcessorPipeline,
                                  RenameObservationsProcessorStep, TokenizerProcessorStep,
                                  UnnormalizerProcessorStep)
    from lerobot.policies.pi0.processor_pi0 import Pi0NewLineProcessor
    from lerobot.processor.converters import policy_action_to_transition, transition_to_policy_action
    pre = PolicyProcessorPipeline(steps=[RenameObservationsProcessorStep(rename_map={}),
        AddBatchDimensionProcessorStep(), Pi0NewLineProcessor(),
        TokenizerProcessorStep(tokenizer_name=str(tokenizer_path.resolve()),
                               max_length=config.tokenizer_max_length, padding='max_length'),
        DeviceProcessorStep(device=config.device),
        NormalizerProcessorStep(features={**config.input_features, **config.output_features},
                                norm_map=config.normalization_mapping, stats=stats)], name='policy_preprocessor')
    post = PolicyProcessorPipeline(steps=[UnnormalizerProcessorStep(features=config.output_features,
        norm_map=config.normalization_mapping, stats=stats), DeviceProcessorStep(device='cpu')],
        name='policy_postprocessor', to_transition=policy_action_to_transition,
        to_output=transition_to_policy_action)
    return pre, post


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--family', choices=['pi0', 'fastwam'], required=True)
    p.add_argument('--dataset-root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, required=True, help='Local pretrained policy, not an empty directory')
    p.add_argument('--tokenizer', type=Path, help='Local PaliGemma tokenizer directory (PI0)')
    p.add_argument('--device', default='cuda')
    p.add_argument('--steps', type=int)
    p.add_argument('--batch-size', type=int)
    p.add_argument('--num-workers', type=int, default=4)
    p.add_argument('--save-freq', type=int, default=2000)
    p.add_argument('--resume', type=Path, help='A checkpoint directory created by this trainer')
    args = p.parse_args()
    if args.family == 'pi0' and (not args.tokenizer or not (args.tokenizer/'tokenizer.model').is_file()):
        p.error('PI0 training requires --tokenizer with tokenizer.model')
    if not args.checkpoint.is_dir():
        p.error('Prepare the pretrained policy at --checkpoint first')
    if args.output.exists() and any(args.output.iterdir()) and not args.resume:
        p.error('Use a fresh --output directory or --resume')
    import draccus
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    from lerobot.configs.default import DatasetConfig
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.datasets.factory import make_dataset
    from lerobot.policies.factory import make_policy, make_pre_post_processors

    raw = json.loads(args.config.read_text(encoding='utf-8'))
    total_steps = args.steps or raw['steps']
    batch_size = args.batch_size or raw['batch_size']
    if min(total_steps, batch_size, args.save_freq) < 1 or args.num_workers < 0:
        p.error('steps, batch-size and save-freq must be positive; num-workers nonnegative')
    random.seed(raw['seed'])
    np.random.seed(raw['seed'])
    torch.manual_seed(raw['seed'])
    if args.family == 'fastwam':
        import local_wan
        local_wan.CHECKPOINT = args.checkpoint.resolve()
        import run_eval_local  # Installs the same local Wan loaders as evaluation.
        del run_eval_local
        raw['policy']['type'] = 'fastwam'
    pc = deepcopy(raw['policy'])
    pc.update(device=args.device, push_to_hub=False)
    if args.family == 'pi0':
        pc.update(compile_model=False)
    config = draccus.decode(PreTrainedConfig, pc)
    config.pretrained_path = args.resume/'pretrained_model' if args.resume else args.checkpoint.resolve()
    if args.family == 'pi0':
        config.use_peft = bool(args.resume and (config.pretrained_path/'adapter_config.json').is_file())
    dataset_config = DatasetConfig(repo_id=raw['dataset']['repo_id'], root=str(args.dataset_root.resolve()),
        revision=raw['dataset'].get('revision'), streaming=False, video_backend='pyav')
    dataset = make_dataset(SimpleNamespace(dataset=dataset_config, policy=config, num_workers=args.num_workers,
        seed=raw['seed'], tolerance_s=1e-4))
    policy = make_policy(config, ds_meta=dataset.meta, **({'trainable_peft': True} if args.family == 'pi0' else {}))
    if raw.get('peft') and not args.resume:
        policy = policy.wrap_with_peft(peft_cli_overrides=raw['peft'])
    if args.family == 'pi0':
        pre, post = make_pi0_processors(config, dataset.meta.stats, args.tokenizer)
    else:
        pre, post = make_pre_post_processors(config, dataset_stats=dataset.meta.stats)
    policy.train()
    parameters = [param for param in policy.parameters() if param.requires_grad]
    oc = asdict(config.get_optimizer_preset()) if raw.get('use_policy_training_preset') else raw['optimizer']
    sc = asdict(config.get_scheduler_preset()) if raw.get('use_policy_training_preset') else raw.get('scheduler', {})
    optimizer = torch.optim.AdamW(parameters, lr=oc['lr'], weight_decay=oc['weight_decay'],
        betas=tuple(oc.get('betas', [.9, .95])), eps=oc.get('eps', 1e-8))
    warmup = sc.get('num_warmup_steps', 1000)
    decay_steps = sc.get('num_decay_steps', total_steps)
    ratio = sc.get('decay_lr', oc['lr']*.1)/oc['lr']

    def schedule(step):
        if step < warmup:
            return (step+1)/max(1, warmup)
        progress = min(1, (step-warmup)/max(1, decay_steps-warmup))
        return ratio+(1-ratio)*.5*(1+math.cos(math.pi*progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    generator = torch.Generator().manual_seed(raw['seed'])
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=args.num_workers,
                        pin_memory=True, generator=generator)
    if len(loader) == 0:
        raise ValueError('Dataset is empty')
    effective = deepcopy(raw)
    effective.update(steps=total_steps, batch_size=batch_size, dataset_root=str(args.dataset_root.resolve()),
        initial_checkpoint=str(args.checkpoint.resolve()), trainer='training.train_lerobot',
        optimizer=oc, scheduler=sc)
    start = 0
    if args.resume:
        state = torch.load(args.resume/'training_state.pt', map_location='cpu', weights_only=False)
        if state['config'] != effective:
            raise ValueError('Resume requires unchanged training configuration and dataset root')
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        start = state['step']
        generator.set_state(state['loader_rng'])
        random.setstate(state['python_rng'])
        np.random.set_state(state['numpy_rng'])
        torch.set_rng_state(state['torch_rng'])
        if torch.cuda.is_available() and state['cuda_rng'] is not None:
            torch.cuda.set_rng_state_all(state['cuda_rng'])
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output/'training_config.json').write_text(json.dumps(effective, indent=2)+'\n')
    iterator = iter(loader)
    for step in range(start, total_steps):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            batch = next(iterator)
        optimizer.zero_grad(set_to_none=True)
        loss, _ = policy(pre(batch))
        if not torch.isfinite(loss):
            raise FloatingPointError('Non-finite training loss')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, oc.get('grad_clip_norm', 1), error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        if (step+1) % 20 == 0 or step == start:
            record = {'step': step+1, 'loss': float(loss.detach()), 'lr': scheduler.get_last_lr()[0]}
            print(json.dumps(record), flush=True)
            with (args.output/'metrics.jsonl').open('a') as f:
                f.write(json.dumps(record)+'\n')
        if (step+1) % args.save_freq == 0 or step+1 == total_steps:
            target = args.output/'checkpoints'/f'{step+1:06d}'
            model_dir = target/'pretrained_model'
            model_dir.mkdir(parents=True, exist_ok=False)
            policy.save_pretrained(model_dir)
            config.save_pretrained(model_dir)
            pre.save_pretrained(model_dir)
            post.save_pretrained(model_dir)
            if args.family == 'fastwam':
                # The policy tensor excludes frozen Wan components. Keep a usable local
                # checkpoint without duplicating these 14 GB files at every save step.
                for name in ['Wan2.2_VAE.safetensors', 'models_t5_umt5-xxl-enc-bf16.safetensors',
                             'google', 'libero_uncond_2cam224_dataset_stats.json']:
                    source = args.checkpoint.resolve()/name
                    if not source.exists():
                        raise FileNotFoundError('Missing frozen FastWAM component: '+str(source))
                    (model_dir/name).symlink_to(os.path.relpath(source, model_dir),
                                               target_is_directory=source.is_dir())
            (model_dir/'train_config.json').write_text(json.dumps(effective, indent=2)+'\n')
            torch.save({'step': step+1, 'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
                        'config': effective, 'loader_rng': generator.get_state(),
                        'python_rng': random.getstate(), 'numpy_rng': np.random.get_state(),
                        'torch_rng': torch.get_rng_state(),
                        'cuda_rng': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None},
                       target/'training_state.pt')
            print('Saved', model_dir, flush=True)


if __name__ == '__main__':
    main()
