# Environments and model assets

## Three isolated environments

Do not install all three dependency sets into one environment. The older PyTorch environment runs DP networks; the MetaWorld simulator runs in the π₀ environment through a socket subprocess. This follows the original experiment's compatibility arrangement.

| Component | DP | π₀ / PACE / AutoHorizon / AAC | FastWAM |
|---|---|---|---|
| Python | 3.9.18 | 3.11.16 | 3.12.14 |
| PyTorch | 1.12.1, Conda CUDA 11.6 | 2.7.1+cu128 | 2.11.0+cu128 |
| Torchvision | 0.13.1 | 0.22.1+cu128 | 0.26.0+cu128 |
| NumPy | 1.23.3 | 2.2.6 | 2.2.6 |
| MuJoCo | 3.3.7 | 3.8.1 | 3.8.1 |
| Robosuite | 1.4.0 | 1.4.0 | 1.4.0 |
| LeRobot | Not used | Bundled 0.4.4 source | Bundled 0.6.2 source |
| Transformers | Not used for DP inference | Bundled modified 4.53.3 source | 5.5.4 |
| PEFT | Not used | 0.21.0 | Not used |
| Diffusers | 0.11.1 | 0.35.2 | 0.39.0 |

The table records versions installed on the inventory date; it is not a claim that the historical experiment used a fully locked environment. See each environment's `versions.json` for complete versions. Create new environments with the manifests in `environments/` and `setup_env.sh`. The installer supports Linux x86_64, not native Windows.

The DP installation manifest resolves the Numba/llvmlite conflict by pairing `numba==0.56.4` with `llvmlite==0.39.1`, consistent with the Conda-locked build. The original server pip list is archived at `environments/dp/requirements-snapshot.txt`; the installer uses a smaller `requirements-pip.txt` containing packages needed for this repository's training and inference. Installation ends with `pip check` and fails if dependencies conflict.

## Local path configuration

After cloning, run `cp paths.example.json paths.local.json` and set the three `*_python` fields to absolute interpreter paths. You can reuse existing compatible environments without reinstalling. Entry points use the complete Python paths, so `conda activate` is unnecessary.

`paths.local.json` is machine-specific and is not committed; `paths.example.json` is the public template.

## Create environments with Conda

The installation script creates environments as follows. Skip installation if you are reusing compatible environments.

```bash
cd /absolute/path/to/VTR
source "$(conda info --base)/etc/profile.d/conda.sh"

bash setup_env.sh dp
bash setup_env.sh pi0
bash setup_env.sh fastwam
```

The scripts create `runtime/envs/vtr_dp`, `runtime/envs/vtr_pi0`, and `runtime/envs/vtr_fastwam`. DP installs Python 3.9, PyTorch 1.12.1, Torchvision 0.13.1, and CUDA 11.6 runtime libraries from pytorch/conda-forge, then its core pip packages. π₀ uses Python 3.11 and FastWAM uses Python 3.12, each with its own pip manifest. The original `conda-explicit-linux-64.txt` and version snapshots remain for comparison with the old server; the default installer omits unrelated components. Installation needs access to package sources.

The modified Transformers and LeRobot used by π₀ are installed from bundled source with `--no-deps`, preserving the recorded version combination. FastWAM uses a different bundled LeRobot source; do not replace π₀'s Transformers with its 5.x version. The launcher adds the copied LIBERO modules to `PYTHONPATH`, keeping the original DP implementation separate from the hf-libero implementations in the other environments.

After installation, edit the three `*_python` fields in `paths.local.json`, for example:

```json
{
  "dp_python": "/absolute/path/to/VTR/runtime/envs/vtr_dp/bin/python",
  "pi0_python": "/absolute/path/to/VTR/runtime/envs/vtr_pi0/bin/python",
  "fastwam_python": "/absolute/path/to/VTR/runtime/envs/vtr_fastwam/bin/python"
}
```

These are examples of the three fields to edit. Keep the remaining model-path fields, then run:

```bash
python3 tools/prepare_assets.py
python3 tools/check_environment.py
```

## System components without sudo

The source server already had an NVIDIA driver, `xvfb-run`, `Xvfb`, `xauth`, `taskset`, and GLX/EGL support, so sudo was unnecessary there. `environments/system.json` records executable paths, GPUs, and driver versions at inventory time.

```bash
nvidia-smi
command -v xvfb-run Xvfb xauth taskset
```

π₀ and DP use GLX/GLFW inside Xvfb; FastWAM retains its original EGL backend. The Linux host must provide compatible OpenGL libraries. On a new machine, first confirm that the simulator can start, then load the model. Conda can provide Python dependencies, but the NVIDIA driver must come from the host. If system Xvfb/xauth is absent, provide them in a permitted Conda environment or ask an administrator to install them. The package does not run apt/sudo or change the driver. Missing EGL/GLX support is a system issue, not a dataset or model failure.

Robosuite 1.4 defaults to the fixed log path `/tmp/robosuite.log`, which was owned by another account on the source server. The entry point redirects that log within its own process to the current output directory to avoid permission conflicts. It does not alter shared temporary files, installed libraries, or simulator control logic.

## Model assets to prepare separately

| `paths.local.json` field | Asset used in this experiment |
|---|---|
| `dp_libero_checkpoint` | `weights/dp_libero/checkpoints/latest.ckpt`, final EMA weights from 15 epochs for the original lib20 model, not a 30- or 40-step model |
| `dp_metaworld_checkpoint` | `weights/dp_metaworld/checkpoints/latest.ckpt`, final EMA weights from 60 epochs for the original 20new model |
| `pi0_libero_checkpoint` | `weights/pi0_libero/`, complete original v0.4.4 model and pre/postprocessor statistics |
| `pi0_metaworld_checkpoint` | `weights/pi0_metaworld/`, step-28,000 LoRA adapter and processor statistics |
| `pi0_base` | `weights/pi0_base/`, complete base model required by the π₀ MetaWorld adapter |
| `pi0_tokenizer` | `weights/paligemma_tokenizer/`, including `tokenizer.model` and tokenizer configuration |
| `pi0_root` | Used only to identify and rewrite historical paths in old JSON; the directory need not exist |
| `fastwam_checkpoint` | `weights/fastwam/`, including the policy, Wan VAE, UMT5 text encoder, and tokenizer |

The π₀ LIBERO checkpoint configuration records `pepijn223/pi0_libero_finetuned_extra2` as its model source. This package reuses the local copy and its statistics and does not substitute another similarly named model. π₀ MetaWorld combines the local `pi0_base` with the step-28,000 adapter; the adapter alone is insufficient.

The FastWAM source configuration is `ZibinDong/fastwam_libero_uncond_2cam224`. Its directory needs the model configuration, `model.safetensors`, `Wan2.2_VAE.safetensors`, `models_t5_umt5-xxl-enc-bf16.safetensors`, the `google/umt5-xxl/` tokenizer, and pre/postprocessor configurations and statistics. `local_wan.py` retains the original Wan VAE and text-encoder loading logic: the frozen text encoder stays on the CPU, prompt embeddings are cached, and the policy and VAE use the GPU.

The public Git repository does not contain `weights/`. See [WEIGHTS.md](WEIGHTS.md) for model downloads and verification; original file hashes remain in `WEIGHTS.sha256`. Training datasets and historical inference results are not included. See [TRAINING.md](TRAINING.md) for public datasets and the supplied training pipeline.

`prepare_assets.py` generates JSON and runtime links for available weights under `runtime/assets/`, rebinding paths after migration. Missing weights for unrelated experiments do not block a selected profile; the launcher checks its required models and reports missing assets. The DP MetaWorld task-ID mapping is included. The script also rebuilds the shared resource links for the three LIBERO copies.

When migrating a complete local copy, keep `weights/`, update the three Python interpreter paths, and run `python3 tools/prepare_assets.py` to rebuild runtime paths and links. Keep installed environments under `runtime/envs/` if they remain usable. Weight fields already use relative paths. Do not treat different base models as identical weights.

## Compute resources and reproducibility

π₀ LIBERO VTR and its three ablations default to one Torch/OMP/MKL thread per process; other profiles default to four, and OpenBLAS uses one. Limit CPU affinity with `--cpus`. FastWAM's CPU text encoder needs extra system RAM. Loading the π₀ MetaWorld base model and adapter can peak above steady-state GPU memory use. AAC samples eight action trajectories per query and needs more GPU memory. Choose a GPU with sufficient free capacity using `nvidia-smi`; the launcher does not terminate other users' processes.

For each LIBERO model, paired fixed/VTR runs use the same weights, initial-state indices, and model-specific protocol. FastWAM's 400/700-step budgets and 30-step stable phase differ from π₀/DP. MetaWorld keeps the original experiment's environment-reset procedure instead of adopting the later paired-initial-state evaluation. Thread scheduling, hardware, library versions, and random-number call order can affect reruns. The package provides auditable code and parameters, but does not promise bitwise identical episode results on every machine.
