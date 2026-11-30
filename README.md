# VTR: Adaptive Action Chunking via Velocity Trends for Robotic Manipulation

Adaptive Action Chunking via Velocity Trends for Robotic Manipulation.

This repository targets **Linux x86_64 servers with NVIDIA GPUs**. It provides DP training, π₀ fine-tuning, optional FastWAM fine-tuning, and evaluations for fixed action chunks, VTR, PACE, AutoHorizon, AAC, ablations, and timing. VTR is an inference-time scheduler and does not require retraining the policy. Its current scan of the full candidate action sequence is preserved.

**Model weights and datasets are not committed to Git history.** The self-trained DP weights and π₀ MetaWorld adapter are available in [GitHub Releases](https://github.com/VCL-HNU/VTR/releases/tag/self-trained-weights-v1). See [WEIGHTS.md](WEIGHTS.md) for download, extraction, and verification commands for both self-trained and third-party public weights, and [TRAINING.md](TRAINING.md) for public datasets and training instructions. Prepare the required model before inference.

**Choose an idle NVIDIA GPU and replace `--gpu 4` with its device index. The matched timing experiment requires exclusive use of one RTX A6000 throughout; do not run other inference or training jobs on it concurrently.**

Run each command below separately. The examples use one thread and CPU cores 24 and 25; change the core numbers to match your machine. The launcher prepares repository paths and saves results under `outputs/<experiment>/<timestamp>/`.

**Each inference command reports the four task-group success rates, overall success rate, successful episode count, progress, and status for that run.** The summary is saved to `aggregate_summary.json`, printed in the terminal, and written to `launcher.log`. Per-episode records and the evaluator's native results remain available. Ordinary runs update the summary about every 15 seconds; matched timing summarizes each method after measurement to avoid affecting the timings. Summaries cover only the current run.

The fixed-chunk π₀ LIBERO profile uses a chunk length of 50 only. Other inference parameters, seeds, weights, and episode counts follow the current configurations. See [ENVIRONMENT.md](ENVIRONMENT.md) for environment setup.

## First-time setup

```bash
git clone https://github.com/VCL-HNU/VTR.git
cd VTR
cp paths.example.json paths.local.json
```

Create three separate environments as described in [ENVIRONMENT.md](ENVIRONMENT.md), then set the three `*_python` fields in `paths.local.json` to the absolute paths of their interpreters. Prepare `weights/` using [WEIGHTS.md](WEIGHTS.md) before running inference. Git ignores the local path file, weights, runtime cache, and outputs. Keep an existing local configuration if you already have one.

```bash
python3 tools/prepare_assets.py
python3 tools/check_environment.py
```

To check the source package without installing the model environments or downloading weights:

```bash
python3 tools/verify_bundle.py
python3 run.py --list
python3 run.py pi0_libero_vtr --dry-run
```

To download public assets using the π₀ environment with `huggingface_hub` installed (downloads occur only when you run these commands):

```bash
PI0_PY="$PWD/runtime/envs/vtr_pi0/bin/python"
"$PI0_PY" tools/download_public.py pi0_libero
"$PI0_PY" tools/download_public.py tokenizer
# Optional: FastWAM and the MetaWorld base model
"$PI0_PY" tools/download_public.py fastwam
"$PI0_PY" tools/download_public.py pi0_base
```

Public models are pinned to specific revisions. The downloader also copies the archived model and processor configurations. Training or adapter configuration provides MetaWorld's four-dimensional state/action interface; the base model retains its standard 32-dimensional padded interface. Run `python3 tools/prepare_assets.py` after downloading. You only need the weights for the experiment you plan to run. If PaliGemma access is denied, accept its terms on the model page and authenticate with `huggingface-cli login`.

## Training and public datasets

| Use | Public dataset | Training entry point |
|---|---|---|
| DP LIBERO | [Official LIBERO HDF5 dataset](https://github.com/Lifelong-Robot-Learning/LIBERO#datasets) | `train.py dp_libero` |
| DP MetaWorld / π₀ MetaWorld | [LeRobot MetaWorld MT50](https://huggingface.co/datasets/lerobot/metaworld_mt50) | `train.py dp_metaworld` / `pi0_metaworld` |
| π₀ LIBERO / optional FastWAM fine-tuning | [HuggingFaceVLA LIBERO](https://huggingface.co/datasets/HuggingFaceVLA/libero) | `train.py pi0_libero` / `fastwam_libero` |

DP hyperparameters were extracted from the original experiment checkpoints: 15 epochs for LIBERO and 60 for MetaWorld, evaluated using the final EMA weights. The π₀ MetaWorld adapter at step 28,000 is used for evaluation. The training code supports episode-level validation splits, task-balanced sampling, MetaWorld success filtering and padding masks, EMA, checkpointing, and resumption. See [TRAINING.md](TRAINING.md) for data conversion, commands, parent checkpoints, and evaluation with newly trained weights.

The original selected episode IDs were not archived with the older checkpoints. New training runs save `split.json` for auditability; a changed public dataset revision does not imply the same training split. The optional FastWAM fine-tuning example is separate from the recipe used to produce its public checkpoint.

## Pre-run checks

After configuring the required environment and weights, run a one-task, one-episode check before a full experiment:

```bash
python3 tools/prepare_assets.py
python3 tools/check_environment.py
python3 tools/validate_cli.py
python3 run.py pi0_libero_vtr --gpu 0 --threads 1 --smoke
python3 run.py dp_libero_fixed20 --gpu 0 --threads 1 --smoke
python3 run.py fastwam_libero_fixed30 --gpu 0 --threads 1 --smoke
```

`--smoke` checks model loading, simulation, and result writing; it is not a paper result. Ordinary inference can use a compatible NVIDIA GPU. Matched timing requires an exclusive RTX A6000. Check available CPU cores with `lscpu`; change or omit `--cpus` if cores 24 and 25 are unavailable.

The repository includes Linux CPU checks for source hashes, 17 evaluation profiles, VTR/ablation configuration, data windows and masks, a small training run, EMA checkpoint inference, and resumption. GPU simulation and full training must be validated on the target server.

## LIBERO: DP

```bash
# Fixed chunk length 20
python3 run.py dp_libero_fixed20 --gpu 4 --threads 1 --cpus 24,25

# VTR
python3 run.py dp_libero_vtr --gpu 4 --threads 1 --cpus 24,25
```

## LIBERO: FastWAM

```bash
# Fixed chunk length 30
python3 run.py fastwam_libero_fixed30 --gpu 4 --threads 1 --cpus 24,25

# VTR
python3 run.py fastwam_libero_vtr --gpu 4 --threads 1 --cpus 24,25
```

## LIBERO: π₀

```bash
# Fixed chunk length 50
python3 run.py pi0_libero_fixed50 --gpu 4 --threads 1 --cpus 24,25

# VTR
python3 run.py pi0_libero_vtr --gpu 4 --threads 1 --cpus 24,25

# PACE
python3 run.py pi0_libero_pace --gpu 4 --threads 1 --cpus 24,25

# AutoHorizon
python3 run.py pi0_libero_autohorizon --gpu 4 --threads 1 --cpus 24,25

# AAC
python3 run.py pi0_libero_aac --gpu 4 --threads 1 --cpus 24,25
```

## LIBERO: Matched π₀ timing (idle A6000 required)

One inference process keeps a single π₀ model loaded. It rotates the fixed-50, PACE, AutoHorizon, AAC, and VTR methods across matched tasks, initial states, and seeds. Each method runs 40 tasks × 50 episodes, for 10,000 episodes in total.

**Run on an idle NVIDIA RTX A6000.** The entry point checks the GPU model, processes, utilization, and memory use. It refuses to start on a busy GPU and stops timing if another GPU process appears. Run the five methods within this one process, not as parallel jobs.

Timing includes preprocessing, policy inference, chunk selection, simulation steps, and GPU rendering. It excludes model loading, environment reset, warmup, and file writes. Each method has three warmup queries. Per-episode times and `timing_summary.json` are saved directly.

```bash
python3 run.py pi0_libero_timing --gpu 4 --threads 1 --cpus 24,25
```

## LIBERO: π₀ VTR ablations

```bash
# Single EWMA
python3 run.py pi0_libero_ablation_single_ewma --gpu 4 --threads 1 --cpus 24,25

# Without lookahead truncation
python3 run.py pi0_libero_ablation_without_lookahead_truncation --gpu 4 --threads 1 --cpus 24,25

# Without dynamic chunk-size mapping
python3 run.py pi0_libero_ablation_without_dynamic_chunk_size_mapping --gpu 4 --threads 1 --cpus 24,25
```

## MetaWorld: π₀

```bash
# Fixed chunk length 50
python3 run.py pi0_metaworld_fixed50 --gpu 4 --threads 1 --cpus 24,25

# VTR
python3 run.py pi0_metaworld_vtr --gpu 4 --threads 1 --cpus 24,25
```

## MetaWorld: DP

```bash
# Fixed chunk length 20
python3 run.py dp_metaworld_fixed20 --gpu 4 --threads 1 --cpus 24,25

# VTR
python3 run.py dp_metaworld_vtr --gpu 4 --threads 1 --cpus 24,25
```
