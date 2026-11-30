# Public datasets, training, and weight integration

## Environment and scope

First create the separate Linux environments and configure `paths.local.json` as described in [ENVIRONMENT.md](ENVIRONMENT.md). VTR itself needs no training. After training a policy, evaluate fixed chunks and VTR with the same policy weights. Git tracks the code, configurations, and download entry points; datasets, models, and generated training outputs are ignored.

```bash
DP_PY="$PWD/runtime/envs/vtr_dp/bin/python"
PI0_PY="$PWD/runtime/envs/vtr_pi0/bin/python"
FASTWAM_PY="$PWD/runtime/envs/vtr_fastwam/bin/python"
```

The network, noise schedule, learning rate, batch size, and epoch count in `configs/training/dp_*.json` came from the original checkpoints. The data readers, training loops, and checkpoint writers are newly supplied portable implementations. Original data caches, training logs, and episode ID splits were not archived; retraining should not be described as bitwise reconstruction of the historical weights. The original DP MetaWorld record reports 2,218 training and 247 validation trajectories. This pipeline filters `next.success` in the pinned public dataset revision and holds out 10% of episodes by task. Use the generated `manifest.json` and `split.json` to inspect the actual split.

## 1. Download public training data

### DP LIBERO: Official HDF5

See the [official LIBERO download instructions](https://github.com/Lifelong-Robot-Learning/LIBERO#datasets) or the [original HDF5 dataset collection on Hugging Face](https://huggingface.co/datasets/yifengzhu-hf/LIBERO-datasets). The repository downloader can fetch only the original HDF5 files for the four evaluation suites:

```bash
"$PI0_PY" tools/download_public.py libero_hdf5
```

DP needs 40 `*_demo.hdf5` files across `libero_spatial`, `libero_object`, `libero_goal`, and `libero_10`. The downloader stores them in `datasets/libero_hdf5/`. The converter matches exact file names in the repository's evaluation-task order and fails on missing or duplicate files. Keep these HDF5 files separate from the LeRobot-format dataset below.

### MetaWorld MT50 and LeRobot LIBERO

The following public revisions are pinned in the training configurations and downloader so that changes to upstream `main` do not silently change the data source:

```bash
"$PI0_PY" tools/download_public.py metaworld
"$PI0_PY" tools/download_public.py libero
```

- MetaWorld: [lerobot/metaworld_mt50](https://huggingface.co/datasets/lerobot/metaworld_mt50), revision `b46a1c185a2368660650a82ac5a5083a56722f48`, stored in `datasets/metaworld/`.
- LIBERO: [HuggingFaceVLA/libero](https://huggingface.co/datasets/HuggingFaceVLA/libero), revision `86958911c0f959db2bbbdb107eb3e17c5f9c798e`, stored in `datasets/libero_lerobot/`.

These are public snapshots verified when this pipeline was added; they do not imply that the historical experiments pinned the same commits. Each dataset directory should contain `meta/info.json`, `data/`, and the image/video files listed in its metadata. Do not commit downloaded datasets to GitHub.

## 2. Convert DP data

Convert original LIBERO HDF5 data in the DP environment and MetaWorld LeRobot data in the π₀ environment. This keeps the newer data stack out of DP's older PyTorch environment.

```bash
"$DP_PY" -m training.prepare_data libero \
  --source datasets/libero_hdf5 --output datasets/dp_libero

"$PI0_PY" -m training.prepare_data metaworld \
  --source datasets/metaworld --output datasets/dp_metaworld
```

Conversion preserves episode boundaries and writes memory-mapped arrays and `manifest.json`; it does not flip images. MetaWorld keeps only episodes explicitly labeled successful and maps instructions to this repository's 50 task IDs using `assets/task_descriptions.json`, without relying on upstream task indices. If instruction names change upstream, the converter fails with an explicit error. Supply `--task-map mapping.json` to map instruction strings to repository task IDs explicitly.

Validation is split by episode, and statistics are computed from training episodes only. Temporal windows never cross episode boundaries; missing start/end frames are padded with the corresponding boundary frame. The MetaWorld loss excludes padded action labels through `valid_mask`. Inspect `manifest.json` and `split.json` for the final mapping and split.

## 3. Train DP

```bash
# Original checkpoint settings: LIBERO, 15 epochs, batch 256, horizon 24, execute 20 steps
python3 train.py dp_libero --dataset-root datasets/dp_libero \
  --output outputs/train/dp_libero --gpu 0

# Original checkpoint settings: MetaWorld, 60 epochs, batch 128, horizon 24, execute 20 steps
python3 train.py dp_metaworld --dataset-root datasets/dp_metaworld \
  --output outputs/train/dp_metaworld --gpu 0
```

Adjust resource use with `--batch-size`, `--num-workers`, and `--epochs`. These changes are recorded in the output configuration and change the training setup. For an initial check, use a fresh output directory:

```bash
python3 train.py dp_metaworld --dataset-root datasets/dp_metaworld \
  --output outputs/train/dp_smoke --gpu 0 --batch-size 2 --num-workers 0 --max-steps 2
```

The model writes `checkpoints/latest.ckpt` with `cfg`, `model`, `ema_model`, optimizer, and random-state data, compatible with the repository's DP evaluator. Resume with the same configuration and dataset directory at the next saved epoch. A run truncated by `--max-steps` is for debugging and does not promise exact minibatch resumption within a partial epoch.

```bash
python3 train.py dp_metaworld --dataset-root datasets/dp_metaworld \
  --output outputs/train/dp_metaworld --gpu 0 \
  --resume outputs/train/dp_metaworld/checkpoints/latest.ckpt
```

## 4. Fine-tune π₀

See [WEIGHTS.md](WEIGHTS.md) for the public parent model and tokenizer. The archived LIBERO configuration continues fine-tuning `pepijn223/pi0_libero_finetuned_extra` for 10,000 steps; MetaWorld applies LoRA fine-tuning to the base model. Interface settings and archived hyperparameters are in `configs/training/pi0_*.json`, without committing weight files.

```bash
"$PI0_PY" tools/download_public.py pi0_libero_parent
"$PI0_PY" tools/download_public.py pi0_base
"$PI0_PY" tools/download_public.py tokenizer

python3 train.py pi0_libero --dataset-root datasets/libero_lerobot \
  --output outputs/train/pi0_libero --gpu 0 \
  --checkpoint weights/pi0_libero_parent --tokenizer weights/paligemma_tokenizer

# Train for 30,000 steps, saving every 2,000; paper inference uses the step-28,000 adapter
python3 train.py pi0_metaworld --dataset-root datasets/metaworld \
  --output outputs/train/pi0_metaworld --gpu 0 \
  --checkpoint weights/pi0_base --tokenizer weights/paligemma_tokenizer
```

The archived MetaWorld settings use seed 42, batch size 64, learning rate 2.5e-5, main LoRA rank 32, and language-model rank 16. See the configuration for target layers, fully trained modules, and scheduler settings. With `use_policy_training_preset`, the policy's optimizer/scheduler preset is used and the effective settings are saved in `training_config.json`. The new entry point reads local LeRobot data with default random shuffling; the historical streaming mode was not reconstructed. Training saves processors and current dataset statistics so that inference retains normalization.

For an initial check, add `--steps 2 --batch-size 1 --num-workers 0` and use a separate output directory. Memory requirements depend on training, not inference. Full LIBERO fine-tuning generally needs a GPU with substantial memory; reducing the batch size changes the training setup.

Checkpoints are stored under paths such as `checkpoints/028000/pretrained_model/`. A LoRA directory contains the adapter, configuration, processors, and statistics, and still requires the base model. `--resume outputs/train/pi0_metaworld/checkpoints/028000` restores model and optimizer states and the step count. The data iterator starts a new pass, so sample order need not match an uninterrupted run.

## 5. Optional FastWAM fine-tuning

Paper inference uses the public FastWAM checkpoint and does not require training it. The repository also provides a full-parameter fine-tuning entry point with local Wan components for further research. Its default batch size of 1 and 10,000 steps are a runnable example, **not the recipe used to train the public checkpoint**. See the [FastWAM upstream code](https://github.com/yuantianyuan01/FastWAM) and [public model card](https://huggingface.co/ZibinDong/fastwam_libero_uncond_2cam224) for the original model.

```bash
"$PI0_PY" tools/download_public.py fastwam
python3 train.py fastwam_libero --dataset-root datasets/libero_lerobot \
  --output outputs/train/fastwam_libero --gpu 0 --checkpoint weights/fastwam \
  --batch-size 1 --steps 10000
```

Future image and action sequences follow FastWAM's delta-time indices; a single image is not repeated as the training target. The Wan VAE and frozen text encoder use the same local components as evaluation. A saved `pretrained_model` links to those components in the initial checkpoint instead of duplicating roughly 14 GB each time. Keep the initial checkpoint for evaluation; when moving a training directory separately, carry or dereference those links. Training needs much more GPU memory than inference, and this large-model training path still needs verification on a GPU server.

## 6. Use new weights for evaluation

Change only the corresponding fields in local `paths.local.json` to preserve the original weights. For example:

```json
{
  "dp_libero_checkpoint": "outputs/train/dp_libero/checkpoints/latest.ckpt",
  "dp_metaworld_checkpoint": "outputs/train/dp_metaworld/checkpoints/latest.ckpt",
  "pi0_metaworld_checkpoint": "outputs/train/pi0_metaworld/checkpoints/028000/pretrained_model"
}
```

Keep the other fields in the file. Similarly, point π₀ LIBERO and FastWAM to their respective `pretrained_model` directories. Then run:

```bash
python3 tools/prepare_assets.py
python3 run.py dp_metaworld_fixed20 --gpu 0 --threads 1 --smoke
python3 run.py dp_metaworld_vtr --gpu 0 --threads 1 --smoke
```

Newly trained weights will not match `WEIGHTS.sha256`, which verifies the original experiment files. Fixed-chunk and VTR paired evaluations must use identical weights so that retraining differences are not attributed to the scheduler. This pipeline covers simulated-policy training; it does not include real-robot data collection or hardware workflows.
