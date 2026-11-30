"""CPU checks for episode boundaries, masked targets, EMA saving and evaluator loading."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'code/DP/diffusion_policy'))
from training.data import EpisodeWindows, split_episodes


class DatasetTests(unittest.TestCase):
    @unittest.skipUnless(sys.platform == 'linux', 'Linux symlink/flock staging')
    def test_partial_assets_and_moved_lora_paths(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location('prepare_assets_test', ROOT/'tools/prepare_assets.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            module.ROOT = root
            paths = json.loads((ROOT/'paths.example.json').read_text())
            for name in ['pi0_base', 'pi0_metaworld', 'paligemma_tokenizer']:
                (root/'weights'/name).mkdir(parents=True)
            (root/'weights/pi0_base/config.json').write_text('{}')
            (root/'weights/pi0_base/model.safetensors').write_bytes(b'fixture')
            (root/'weights/pi0_metaworld/adapter_config.json').write_text(json.dumps(
                {'base_model_name_or_path': '/retired-machine/weights/pi0_base'}))
            (root/'weights/pi0_metaworld/policy_preprocessor.json').write_text(json.dumps({'steps': [
                {'registry_name': 'tokenizer_processor', 'config': {'tokenizer_name': '/retired-tokenizer'}}]}))
            (root/'assets/libero_assets').mkdir(parents=True)
            for name in ['libero_dp', 'libero_pi0', 'libero_fastwam']:
                (root/'code'/name/'libero/libero').mkdir(parents=True)
            paths_file = root/'paths.json'
            paths_file.write_text(json.dumps(paths))
            ready = module.prepare(paths_file, required_models=['pi0_base', 'pi0_metaworld_checkpoint'])
            adapter = json.loads((Path(ready['pi0_metaworld_checkpoint'])/'adapter_config.json').read_text())
            self.assertEqual(adapter['base_model_name_or_path'], ready['pi0_base'])
            pre = json.loads((Path(ready['pi0_metaworld_checkpoint'])/'policy_preprocessor.json').read_text())
            self.assertEqual(pre['steps'][0]['config']['tokenizer_name'], str(root/'weights/paligemma_tokenizer'))
            self.assertFalse(Path(ready['dp_libero_checkpoint']).exists())
            self.assertTrue((root/'code/libero_pi0/libero/libero/assets').samefile(root/'assets/libero_assets'))

    def test_split_disjoint_and_deterministic(self):
        rows = [{'id': f'{t}_{i}', 'task_index': t} for t in range(2) for i in range(10)]
        train, val = split_episodes(rows)
        self.assertEqual((len(train), len(val)), (18, 2))
        self.assertFalse({r['id'] for r in train} & {r['id'] for r in val})
        self.assertEqual((train, val), split_episodes(rows))

    def test_windows_pad_within_episode(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            np.save(root/'action.npy', np.arange(4, dtype=np.float32)[:, None])
            np.save(root/'state.npy', np.arange(4, dtype=np.float32)[:, None])
            row = {'id': 'x', 'task_index': 1, 'length': 4,
                   'arrays': {'action': 'action.npy', 'state': 'state.npy'}}
            data = EpisodeWindows(root, [row], {'horizon': 4, 'n_obs_steps': 2,
                'pad_before': 1, 'pad_after': 2}, {'obs': {'state': {'shape': [1]},
                'task_id': {'shape': [2]}}, 'action': {'shape': [1]}})
            np.testing.assert_array_equal(data[0]['action'][:, 0], [0, 0, 1, 2])
            np.testing.assert_array_equal(data[0]['valid_mask'], [False, True, True, True])
            np.testing.assert_array_equal(data[len(data)-1]['action'][:, 0], [2, 3, 3, 3])
            np.testing.assert_array_equal(data[len(data)-1]['valid_mask'], [True, True, False, False])
            np.testing.assert_array_equal(data[0]['obs']['task_id'], [[0, 1], [0, 1]])
            with self.assertRaises(IndexError):
                _ = data[len(data)]
            data.close()

    def test_global_validation_budget(self):
        rows = [{'id': f'{t}_{i}', 'task_index': t} for t in range(5) for i in range(493)]
        train, val = split_episodes(rows)
        self.assertEqual((len(train), len(val)), (2218, 247))


class PolicyTests(unittest.TestCase):
    def test_libero_hdf5_conversion_covers_exact_40_tasks(self):
        import h5py
        from types import SimpleNamespace
        from training.prepare_data import libero
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, output = root/'source', root/'converted'
            source.mkdir()
            output.mkdir()
            for bddl in (ROOT/'code/libero_dp/libero/libero/bddl_files').rglob('*.bddl'):
                file = source/(bddl.stem+'_demo.hdf5')
                with h5py.File(file, 'w') as f:
                    for i in range(2):
                        demo = f.create_group(f'data/demo_{i}')
                        demo.create_dataset('actions', data=np.zeros((6, 7), dtype=np.float32))
                        for key, shape in [('agentview_rgb', (16, 16, 3)), ('eye_in_hand_rgb', (16, 16, 3)),
                                           ('ee_pos', (3,)), ('ee_ori', (3,)), ('gripper_states', (2,))]:
                            dtype = np.uint8 if 'rgb' in key else np.float32
                            demo.create_dataset('obs/'+key, data=np.zeros((6, *shape), dtype=dtype))
            rows = libero(SimpleNamespace(source=source, output=output))
            self.assertEqual(len(rows), 80)
            self.assertEqual({r['task_index'] for r in rows}, set(range(40)))
            image = np.load(output/rows[0]['arrays']['agentview_rgb'])
            self.assertEqual(image.shape, (6, 3, 128, 128))
            self.assertEqual(image.dtype, np.uint8)

    def test_masked_loss_ignores_padding(self):
        import torch
        from diffusion_policy.policy.masked_diffusion_unet_image_policy import masked_action_mse
        a = torch.tensor([[[1.], [100.]]])
        b = torch.zeros_like(a)
        loss = masked_action_mse(a, b, torch.tensor([[True, False]]))
        self.assertEqual(loss.item(), 1.)

    def test_cpu_training_checkpoint_and_inference(self):
        import dill
        import torch
        torch.set_num_threads(1)
        from diffusion_policy.common.pytorch_util import dict_apply
        from training.prepare_data import save_episode
        from training.data import load_manifest
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_root = root/'data'
            data_root.mkdir()
            cfg = json.loads((ROOT/'configs/training/dp_metaworld.json').read_text())
            shape = {'obs': {'image': {'shape': [3, 32, 32], 'type': 'rgb'},
                'state': {'shape': [4], 'type': 'low_dim'},
                'task_id': {'shape': [2], 'type': 'low_dim'}}, 'action': {'shape': [4]}}
            cfg['shape_meta'] = cfg['policy']['shape_meta'] = cfg['policy']['obs_encoder']['shape_meta'] = shape
            cfg['policy'].update(horizon=8, n_action_steps=4, down_dims=[16, 32],
                                 diffusion_step_embed_dim=16, num_inference_steps=2)
            cfg['policy']['obs_encoder'].update(crop_shape=[28, 28], lowdim_feature_dim=8, task_feature_dim=8)
            cfg['dataset'].update(horizon=8, pad_after=6)
            cfg['training'].update(num_epochs=2, val_every=1)
            rows = []
            for i in range(4):
                rows.append(save_episode(data_root, f'ep_{i}', i//2,
                    {'image': np.full((8, 3, 32, 32), i, dtype=np.uint8),
                     'state': np.zeros((8, 4), dtype=np.float32),
                     'action': np.full((8, 4), .1*i, dtype=np.float32)}))
            (data_root/'manifest.json').write_text(json.dumps({'format': 'vtr-episodes-v1',
                'benchmark': 'metaworld', 'episodes': rows}))
            config_path = root/'config.json'
            config_path.write_text(json.dumps(cfg))
            output = root/'train'
            command = [sys.executable, '-m', 'training.train_dp', '--config', str(config_path),
                '--dataset-root', str(data_root), '--output', str(output), '--device', 'cpu',
                '--batch-size', '2', '--num-workers', '0', '--max-steps', '1']
            env = {**os.environ, 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'PYTHONUTF8': '1'}
            subprocess.run(command, cwd=ROOT, env=env, check=True, timeout=180)
            checkpoint = output/'checkpoints/latest.ckpt'
            # Exercise the actual evaluator loader, not just torch.save/torch.load symmetry.
            sys.path.insert(0, str(ROOT/'code/DP/diffusion_policy'))
            from eval_libero_multitask import load_policy
            policy, saved = load_policy(checkpoint, 'cpu')
            self.assertEqual(saved.policy.n_action_steps, 4)
            dataset = EpisodeWindows(data_root, load_manifest(data_root)['episodes'], cfg['dataset'], shape)
            obs = dict_apply(dataset[0]['obs'], lambda a: torch.from_numpy(a).unsqueeze(0))
            with torch.no_grad():
                prediction = policy.predict_action(obs)['action']
            self.assertEqual(tuple(prediction.shape), (1, 4, 4))
            self.assertTrue(torch.isfinite(prediction).all())
            resumed = [*command[:-1], '2', '--resume', str(checkpoint)]
            subprocess.run(resumed, cwd=ROOT, env=env, check=True, timeout=180)
            payload = torch.load(checkpoint, map_location='cpu', pickle_module=dill)
            self.assertEqual(payload['trainer_state']['global_step'], 2)
            dataset.close()


if __name__ == '__main__':
    unittest.main()
