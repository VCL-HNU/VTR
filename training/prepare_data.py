"""Convert public LIBERO HDF5 / MetaWorld LeRobot data into DP episode arrays."""
import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def save_episode(output, name, task, arrays):
    directory = output/'episodes'/name
    directory.mkdir(parents=True, exist_ok=False)
    length = len(arrays['action'])
    if length < 1 or any(len(a) != length for a in arrays.values()):
        raise ValueError('Empty or unaligned episode: '+name)
    paths = {}
    for key, value in arrays.items():
        value = np.asarray(value)
        if not np.isfinite(value).all():
            raise ValueError('Non-finite training data: '+name+'/'+key)
        path = directory/(key+'.npy')
        np.save(path, value, allow_pickle=False)
        paths[key] = path.relative_to(output).as_posix()
    return {'id': name, 'task_index': task, 'length': length, 'arrays': paths}


def images(array, size=128):
    from PIL import Image
    value = np.asarray(array)
    if value.ndim != 4 or value.shape[-1] != 3:
        raise ValueError('Expected uint8 images [T,H,W,3]')
    return np.stack([np.asarray(Image.fromarray(x.astype(np.uint8)).resize(
        (size, size), Image.Resampling.BILINEAR)).transpose(2, 0, 1) for x in value])


def libero(args):
    import h5py
    config_dir = ROOT/'runtime/libero_training'
    config_dir.mkdir(parents=True, exist_ok=True)
    lib = ROOT/'code/libero_dp/libero/libero'
    (config_dir/'config.yaml').write_text(json.dumps({'benchmark_root': str(lib),
        'bddl_files': str(lib/'bddl_files'), 'init_states': str(lib/'init_files'),
        'assets': str(ROOT/'assets/libero_assets'), 'datasets': str(args.source.resolve())}))
    os.environ['LIBERO_CONFIG_PATH'] = str(config_dir)
    # Import benchmark definitions only, without creating a simulator or reading models.
    sys.path.insert(0, str(ROOT/'code/libero_dp'))
    from libero.libero import benchmark
    suites = ('libero_spatial', 'libero_object', 'libero_goal', 'libero_10')
    rows = []
    files = list(args.source.rglob('*.hdf5')) + list(args.source.rglob('*.h5'))
    for suite_index, suite_name in enumerate(suites):
        suite = benchmark.get_benchmark_dict()[suite_name]()
        for task in range(10):
            name = Path(suite.get_task_demonstration(task)).name
            matches = [p for p in files if p.name == name]
            if len(matches) != 1:
                raise FileNotFoundError(f'Expected exactly one {name}, found {len(matches)}')
            with h5py.File(matches[0], 'r') as f:
                for demo in sorted(f['data'], key=lambda s: int(s.rsplit('_', 1)[1])):
                    group = f['data'][demo]
                    obs = group['obs']
                    # Official LIBERO demos store Cartesian axis-angle under ee_ori.
                    arrays = {'agentview_rgb': images(obs['agentview_rgb']),
                              'eye_in_hand_rgb': images(obs['eye_in_hand_rgb']),
                              'ee_pos': np.asarray(obs['ee_pos'], dtype=np.float32),
                              'ee_ori': np.asarray(obs['ee_ori'], dtype=np.float32),
                              'gripper_states': np.asarray(obs['gripper_states'], dtype=np.float32),
                              'action': np.asarray(group['actions'], dtype=np.float32)}
                    rows.append(save_episode(args.output, f'{suite_name}_{task:02d}_{demo}',
                                             10*suite_index+task, arrays))
    return rows


def metaworld(args):
    # Run this conversion in the pi0 Python 3.11 environment, not the DP environment.
    sys.path.insert(0, str(ROOT/'code/Π0/lerobot/src'))
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    ds = LeRobotDataset(args.repo_id, root=args.source, revision=args.revision,
                        video_backend='pyav')
    descriptions = json.loads((ROOT/'assets/task_descriptions.json').read_text())
    normalize = lambda s: ' '.join(s.strip().lower().split())
    mapping = {normalize(text): int(index) for index, text in descriptions.items()}
    if args.task_map:
        mapping.update({normalize(k): int(v) for k, v in json.loads(args.task_map.read_text()).items()})
    rows, frames, current, skipped = [], [], None, 0

    def flush():
        nonlocal skipped
        if not frames:
            return
        # No guessed success labels: require the public dataset's explicit flags.
        if not any(bool(x['next.success'].item()) for x in frames):
            skipped += 1
            return
        prompt = frames[0]['task']
        if normalize(prompt) not in mapping:
            raise ValueError(f'Unknown MetaWorld instruction: {prompt!r}; supply --task-map')
        task = mapping[normalize(prompt)]
        camera = 'observation.image'
        if camera not in frames[0]:
            keys = [k for k in frames[0] if k.startswith('observation.images.')]
            if len(keys) != 1:
                raise ValueError('Expected one MetaWorld camera')
            camera = keys[0]
        rgb = np.stack([x[camera].numpy().transpose(1, 2, 0) for x in frames])
        rgb = np.clip(np.rint(rgb*255), 0, 255).astype(np.uint8)
        arrays = {'image': images(rgb),
                  'state': np.stack([x['observation.state'].numpy() for x in frames]),
                  'action': np.stack([x['action'].numpy() for x in frames])}
        rows.append(save_episode(args.output, f'metaworld_{current:06d}', task, arrays))

    for index in range(len(ds)):
        item = ds[index]
        episode = int(item['episode_index'].item())
        if current is not None and current != episode:
            flush()
            frames = []
        current = episode
        frames.append(item)
    flush()
    (args.output/'task_descriptions.json').write_text(json.dumps(descriptions, indent=2)+'\n')
    print(f'Retained {len(rows)} successful episodes; excluded {skipped} unsuccessful episodes')
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('benchmark', choices=['libero', 'metaworld'])
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--repo-id', default='lerobot/metaworld_mt50')
    p.add_argument('--revision', default='b46a1c185a2368660650a82ac5a5083a56722f48')
    p.add_argument('--task-map', type=Path, help='Optional JSON instruction -> canonical task index')
    args = p.parse_args()
    if args.output.exists():
        p.error('Use a new output directory; partially converted data are preserved')
    args.output.mkdir(parents=True)
    rows = libero(args) if args.benchmark == 'libero' else metaworld(args)
    expected = 40 if args.benchmark == 'libero' else 50
    if len({r['task_index'] for r in rows}) != expected:
        raise ValueError(f'Expected {expected} tasks in prepared data')
    report = {'format': 'vtr-episodes-v1', 'benchmark': args.benchmark,
              'source': str(args.source.resolve()), 'repo_id': args.repo_id if args.benchmark == 'metaworld' else None,
              'revision': args.revision if args.benchmark == 'metaworld' else None,
              'image_orientation': 'preserved; no additional flip', 'episodes': rows}
    (args.output/'manifest.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print('Prepared', len(rows), 'episodes:', args.output/'manifest.json')


if __name__ == '__main__':
    main()
