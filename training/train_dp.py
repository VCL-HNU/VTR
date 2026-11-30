"""Train the bundled image DP architecture and save evaluator-compatible EMA checkpoints."""
import argparse
from copy import deepcopy
import json
import math
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'code/DP/diffusion_policy'))


def seed_worker(worker_id):
    import numpy as np
    import torch
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


def fit_normalizer(dataset):
    import numpy as np
    from diffusion_policy.model.common.normalizer import LinearNormalizer, SingleFieldLinearNormalizer
    normalizer = LinearNormalizer()
    # Fit only on training episodes; validation statistics must not leak into training.
    for key in ['action', *dataset.shape_meta['obs']]:
        if key == 'task_id' or dataset.shape_meta['obs'].get(key, {}).get('type') == 'rgb':
            normalizer[key] = SingleFieldLinearNormalizer.create_identity()
            continue
        values = np.concatenate([dataset.arrays(row)[key] for row in dataset.episodes])
        field = SingleFieldLinearNormalizer()
        field.fit(values, mode='limits', last_n_dims=1)
        normalizer[key] = field
    return normalizer


def update_ema(ema, model, step, config):
    import torch
    count = max(0, step-config['update_after_step']-1)
    decay = 0 if count <= 0 else 1-(1+count/config['inv_gamma'])**(-config['power'])
    decay = min(config['max_value'], max(config['min_value'], decay))
    with torch.no_grad():
        for averaged, current in zip(ema.parameters(), model.parameters()):
            if current.requires_grad:
                averaged.mul_(decay).add_(current, alpha=1-decay)
            else:
                averaged.copy_(current)
        for averaged, current in zip(ema.buffers(), model.buffers()):
            averaged.copy_(current)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--dataset-root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--batch-size', type=int)
    p.add_argument('--num-workers', type=int)
    p.add_argument('--epochs', type=int)
    p.add_argument('--max-steps', type=int, help='Bound a smoke training run, never a paper result')
    p.add_argument('--resume', type=Path, help='A checkpoint produced by this trainer')
    args = p.parse_args()
    import dill
    import hydra
    import numpy as np
    from omegaconf import OmegaConf
    import torch
    from torch.utils.data import DataLoader, WeightedRandomSampler
    from diffusion_policy.common.pytorch_util import dict_apply
    from training.data import EpisodeWindows, load_manifest, split_episodes

    config = json.loads(args.config.read_text(encoding='utf-8'))
    if args.epochs is not None:
        config['training']['num_epochs'] = args.epochs
    if args.batch_size is not None:
        config['dataloader']['batch_size'] = args.batch_size
    if args.num_workers is not None:
        config['dataloader']['num_workers'] = config['val_dataloader']['num_workers'] = args.num_workers
    if config['training']['num_epochs'] < 1 or config['dataloader']['batch_size'] < 1:
        p.error('epochs and batch size must be positive')
    if args.max_steps is not None and args.max_steps < 1:
        p.error('max-steps must be positive')
    if args.output.exists() and any(args.output.iterdir()) and not args.resume:
        p.error('Use a fresh output directory or --resume')
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest(args.dataset_root)
    if manifest['benchmark'] != config['dataset']['benchmark']:
        raise ValueError('Dataset benchmark does not match training profile')
    seed = config['training']['seed']
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    train_rows, val_rows = split_episodes(manifest['episodes'], seed, config['dataset']['val_ratio'])
    train = EpisodeWindows(args.dataset_root, train_rows, config['dataset'], config['shape_meta'])
    val = EpisodeWindows(args.dataset_root, val_rows, config['dataset'], config['shape_meta'])
    split = {'train': [r['id'] for r in train_rows], 'validation': [r['id'] for r in val_rows]}
    if args.resume and (args.output/'split.json').exists():
        if json.loads((args.output/'split.json').read_text()) != split:
            raise ValueError('Dataset split differs from the resumed run')
    (args.output/'split.json').write_text(json.dumps(split, indent=2)+'\n')
    config['training']['device'] = args.device
    cfg = OmegaConf.create(config)
    model = hydra.utils.instantiate(cfg.policy)
    model.set_normalizer(fit_normalizer(train))
    model.to(args.device)
    ema = deepcopy(model).eval().requires_grad_(False)
    optim_config = {k: v for k, v in config['optimizer'].items() if k != '_target_'}
    optimizer = torch.optim.AdamW(model.parameters(), **optim_config)
    generator = torch.Generator().manual_seed(seed)
    sampler = WeightedRandomSampler(train.weights, len(train), replacement=True, generator=generator)

    def loader(dataset, options, training=False):
        options = dict(options)
        options.pop('shuffle', None)
        if options['num_workers'] == 0:
            options.pop('prefetch_factor', None)
            options.pop('persistent_workers', None)
        return DataLoader(dataset, sampler=sampler if training else None, worker_init_fn=seed_worker,
                          generator=generator, **options)

    train_loader = loader(train, config['dataloader'], True)
    val_loader = loader(val, config['val_dataloader'])
    epochs = config['training']['num_epochs']
    total_steps = epochs*len(train_loader)
    warmup = config['training']['lr_warmup_steps']

    def schedule(step):
        if step < warmup:
            return (step+1)/max(1, warmup)
        progress = min(1, (step-warmup)/max(1, total_steps-warmup))
        return .5*(1+math.cos(math.pi*progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    start_epoch = step = 0
    if args.resume:
        payload = torch.load(args.resume, map_location=args.device, pickle_module=dill)
        if 'trainer_state' not in payload:
            raise ValueError('This checkpoint has no portable trainer state; use it only for evaluation')
        if payload['trainer_state']['dataset_split'] != split:
            raise ValueError('Resume dataset identities differ')
        previous = OmegaConf.to_container(payload['cfg'], resolve=True)
        if previous != config:
            raise ValueError('Resume requires the same model, optimizer, epoch and data configuration')
        model.load_state_dict(payload['state_dicts']['model'])
        ema.load_state_dict(payload['state_dicts']['ema_model'])
        optimizer.load_state_dict(payload['state_dicts']['optimizer'])
        scheduler.load_state_dict(payload['trainer_state']['scheduler'])
        state = payload['trainer_state']
        start_epoch, step = state['next_epoch'], state['global_step']
        random.setstate(state['python_rng'])
        np.random.set_state(state['numpy_rng'])
        torch.set_rng_state(state['torch_rng'].cpu())
        generator.set_state(state['loader_rng'].cpu())
        if torch.cuda.is_available() and state['cuda_rng'] is not None:
            torch.cuda.set_rng_state_all([x.cpu() for x in state['cuda_rng']])
        del payload
    (args.output/'config.json').write_text(json.dumps(config, indent=2)+'\n')
    print(f'Train/validation episodes: {len(train_rows)}/{len(val_rows)}; windows: {len(train)}/{len(val)}', flush=True)
    checkpoint_dir = args.output/'checkpoints'
    checkpoint_dir.mkdir(exist_ok=True)
    for epoch in range(start_epoch, epochs):
        model.train()
        losses = []
        for batch in train_loader:
            batch = dict_apply(batch, lambda x: x.to(args.device, non_blocking=True))
            optimizer.zero_grad(set_to_none=True)
            loss = model.compute_loss(batch)
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite training loss')
            loss.backward()
            if config['training'].get('max_grad_norm'):
                torch.nn.utils.clip_grad_norm_(model.parameters(), config['training']['max_grad_norm'],
                                               error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            step += 1
            update_ema(ema, model, step, config['ema'])
            losses.append(float(loss.detach()))
            if step % 20 == 0:
                print(f'epoch={epoch+1}/{epochs} step={step} loss={losses[-1]:.6f}', flush=True)
            if args.max_steps and step >= args.max_steps:
                break
        val_loss = None
        if (epoch+1) % config['training']['val_every'] == 0 or args.max_steps:
            evaluated = ema if config['training'].get('validation_use_ema', False) else model
            evaluated.eval()
            values = []
            with torch.no_grad():
                for batch in val_loader:
                    batch = dict_apply(batch, lambda x: x.to(args.device))
                    values.append(float(evaluated.compute_loss(batch)))
                    if args.max_steps:
                        break
            val_loss = float(np.mean(values))
        record = {'epoch': epoch+1, 'step': step, 'loss': float(np.mean(losses)),
                  'val_loss': val_loss, 'smoke': bool(args.max_steps)}
        with (args.output/'metrics.jsonl').open('a') as f:
            f.write(json.dumps(record)+'\n')
        print(json.dumps(record), flush=True)
        payload = {'cfg': cfg, 'state_dicts': {'model': model.state_dict(),
                   'ema_model': ema.state_dict(), 'optimizer': optimizer.state_dict()},
                   'trainer_state': {'next_epoch': epoch+1, 'global_step': step,
                   'scheduler': scheduler.state_dict(), 'dataset_split': split,
                   'python_rng': random.getstate(), 'numpy_rng': np.random.get_state(),
                   'torch_rng': torch.get_rng_state(), 'loader_rng': generator.get_state(),
                   'cuda_rng': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}}
        target = checkpoint_dir/'latest.ckpt'
        torch.save(payload, target.with_suffix('.tmp'), pickle_module=dill)
        target.with_suffix('.tmp').replace(target)
        if args.max_steps and step >= args.max_steps:
            break


if __name__ == '__main__':
    main()
