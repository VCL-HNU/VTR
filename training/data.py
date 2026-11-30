"""Episode-disjoint splits and padded DP windows over memory-mapped arrays."""
from bisect import bisect_right
from collections import OrderedDict
import json
import math
from pathlib import Path

import numpy as np


def split_episodes(episodes, seed=42, val_ratio=.1):
    if not 0 < val_ratio < 1:
        raise ValueError('val_ratio must be between zero and one')
    rng = np.random.RandomState(seed)
    train, val = [], []
    groups = [sorted((e for e in episodes if e['task_index'] == task), key=lambda e: e['id'])
              for task in sorted({e['task_index'] for e in episodes})]
    if not groups or any(len(rows) < 2 for rows in groups):
        raise ValueError('Each task needs at least two episodes for a disjoint split')
    # Allocate the global ceil(N*ratio) budget by largest remainder across tasks.
    # For the public 2465 successful MetaWorld episodes this yields 2218 / 247.
    quotas = [max(1, min(len(rows)-1, math.floor(len(rows)*val_ratio))) for rows in groups]
    target = min(len(episodes)-len(groups), max(len(groups), math.ceil(len(episodes)*val_ratio)))
    while sum(quotas) < target:
        i = max((i for i, rows in enumerate(groups) if quotas[i] < len(rows)-1),
                key=lambda i: len(groups[i])*val_ratio-quotas[i])
        quotas[i] += 1
    while sum(quotas) > target:
        i = max((i for i in range(len(groups)) if quotas[i] > 1),
                key=lambda i: quotas[i]-len(groups[i])*val_ratio)
        quotas[i] -= 1
    for rows, n in zip(groups, quotas):
        ids = rng.permutation(len(rows))
        val.extend(rows[i] for i in ids[:n])
        train.extend(rows[i] for i in ids[n:])
    return train, val


class EpisodeWindows:
    """Arrays are opened lazily per worker; at most eight episodes stay mapped."""
    def __init__(self, root, episodes, config, shape_meta):
        self.root = Path(root)
        self.episodes = episodes
        self.config = config
        self.shape_meta = shape_meta
        self.ends = []
        self.starts = []
        self.weights = []
        self._cache = OrderedDict()
        by_task = {}
        for row in episodes:
            length = row['length'] - config['horizon'] + config['pad_before'] + config['pad_after'] + 1
            if length < 1:
                raise ValueError('Episode too short for configured padding: '+row['id'])
            self.starts.append(-config['pad_before'])
            self.ends.append(length + (self.ends[-1] if self.ends else 0))
            by_task[row['task_index']] = by_task.get(row['task_index'], 0) + length
        for i, row in enumerate(episodes):
            n = self.ends[i] - (self.ends[i-1] if i else 0)
            self.weights.extend([1 / by_task[row['task_index']]] * n)

    def __len__(self):
        return self.ends[-1] if self.ends else 0

    def arrays(self, row):
        key = row['id']
        if key not in self._cache:
            self._cache[key] = {
                name: np.load(self.root / path, mmap_mode='r', allow_pickle=False)
                for name, path in row['arrays'].items()
            }
            if len(self._cache) > 8:
                self._cache.popitem(last=False)
        self._cache.move_to_end(key)
        return self._cache[key]

    def __getstate__(self):
        return {**self.__dict__, '_cache': OrderedDict()}

    def close(self):
        self._cache.clear()

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        episode = bisect_right(self.ends, index)
        row = self.episodes[episode]
        start = self.starts[episode] + index - (self.ends[episode-1] if episode else 0)
        ids = np.arange(start, start + self.config['horizon'])
        valid = (ids >= 0) & (ids < row['length'])
        ids = np.clip(ids, 0, row['length']-1)
        arrays = self.arrays(row)
        obs = {}
        for key, meta in self.shape_meta['obs'].items():
            if key == 'task_id':
                value = np.zeros((self.config['n_obs_steps'], meta['shape'][0]), dtype=np.float32)
                value[:, row['task_index']] = 1
            else:
                value = np.array(arrays[key][ids[:self.config['n_obs_steps']]], dtype=np.float32)
                if meta.get('type') == 'rgb':
                    value /= 255
            obs[key] = value
        return {'obs': obs, 'action': np.array(arrays['action'][ids], dtype=np.float32),
                'valid_mask': valid}


def load_manifest(root):
    root = Path(root)
    manifest = json.loads((root/'manifest.json').read_text(encoding='utf-8'))
    if manifest.get('format') != 'vtr-episodes-v1':
        raise ValueError('Expected a dataset prepared by training.prepare_data')
    return manifest
