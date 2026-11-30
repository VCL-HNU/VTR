# Model sources, downloads, and verification

The Git repository contains the reproduction code, environment manifests, configurations, and simulator assets. Large model files are distributed separately. Three self-trained model packages are available in [GitHub Releases](https://github.com/VCL-HNU/VTR/releases/tag/self-trained-weights-v1); links to third-party public models are below. The launcher does not download models automatically. Place the original model files, processors, and statistics at the following paths before running inference. A similarly named model is not necessarily the same checkpoint.

| Path | Contents |
|---|---|
| `weights/dp_libero/checkpoints/latest.ckpt` | DP LIBERO fixed-20 model, final EMA checkpoint after 15 epochs |
| `weights/dp_metaworld/checkpoints/latest.ckpt` | DP MetaWorld 20new model, final EMA checkpoint after 60 epochs |
| `weights/pi0_libero/` | Complete π₀ LIBERO v0.4.4 model, processor configurations, and statistics |
| `weights/pi0_metaworld/` | π₀ MetaWorld LoRA adapter at step 28,000, processors, and statistics |
| `weights/pi0_base/` | Complete base model required by the MetaWorld adapter |
| `weights/paligemma_tokenizer/` | `tokenizer.model` and tokenizer configuration |
| `weights/fastwam/` | FastWAM policy, Wan VAE, UMT5 text encoder, tokenizer, and processor statistics |

## Download public weights

| Asset | Public link | Local path |
|---|---|---|
| π₀ LIBERO v0.4.4 | [lerobot/pi0_libero_finetuned_v044](https://huggingface.co/lerobot/pi0_libero_finetuned_v044); the former name `pepijn223/pi0_libero_finetuned_extra2` redirects here | `weights/pi0_libero/` |
| π₀ MetaWorld base-model tensors | [lerobot/pi0_base](https://huggingface.co/lerobot/pi0_base) | `weights/pi0_base/` |
| π₀ LIBERO fine-tuning parent | [pepijn223/pi0_libero_finetuned_extra](https://huggingface.co/pepijn223/pi0_libero_finetuned_extra) | `weights/pi0_libero_parent/` (training only) |
| FastWAM policy, Wan VAE, UMT5 encoder, and tokenizer | [ZibinDong/fastwam_libero_uncond_2cam224](https://huggingface.co/ZibinDong/fastwam_libero_uncond_2cam224) | `weights/fastwam/` |
| PaliGemma Tokenizer | [google/paligemma-3b-pt-224](https://huggingface.co/google/paligemma-3b-pt-224) | `weights/paligemma_tokenizer/` |

The published SHA-256 values for π₀ LIBERO, the π₀ base model, and FastWAM's three large tensor files match the original file manifest. `tools/download_public.py` pins model revisions and downloads only the requested assets; inference never initiates these downloads.

```bash
PI0_PY="$PWD/runtime/envs/vtr_pi0/bin/python"
"$PI0_PY" tools/download_public.py pi0_libero
"$PI0_PY" tools/download_public.py pi0_base
"$PI0_PY" tools/download_public.py fastwam
"$PI0_PY" tools/download_public.py tokenizer
# Download the parent model only when retraining π₀ LIBERO:
"$PI0_PY" tools/download_public.py pi0_libero_parent
```

The tokenizer command downloads the vocabulary and tokenizer configuration, not the entire PaliGemma vision-language model. If access is restricted, accept the model terms on its page and run `huggingface-cli login`. Do not put access tokens in this repository.

The downloader copies archived model and processor configurations from `configs/pretrained/`. Training configuration or the trained adapter configuration provides MetaWorld's four-dimensional state/action interface; the base model retains its standard 32-dimensional padded interface. The public base model still requires MetaWorld fine-tuning for this experiment. `prepare_assets.py` rewrites historical tokenizer paths for the current machine.

## Download self-trained weights

Release page: [VTR self-trained weights v1](https://github.com/VCL-HNU/VTR/releases/tag/self-trained-weights-v1). The three model packages and their required metadata contain the original experiment files; the weights were neither retrained nor converted.

| Model | Release assets | Contents |
|---|---|---|
| DP LIBERO | [Part 1](https://github.com/VCL-HNU/VTR/releases/download/self-trained-weights-v1/dp_libero.tar.gz.part01), [part 2](https://github.com/VCL-HNU/VTR/releases/download/self-trained-weights-v1/dp_libero.tar.gz.part02), [part 3](https://github.com/VCL-HNU/VTR/releases/download/self-trained-weights-v1/dp_libero.tar.gz.part03) | Final EMA checkpoint after 15 epochs; download all three parts |
| DP MetaWorld | [dp_metaworld.tar.gz](https://github.com/VCL-HNU/VTR/releases/download/self-trained-weights-v1/dp_metaworld.tar.gz) | Final EMA checkpoint after 60 epochs and task-description mapping |
| π₀ MetaWorld | [pi0_metaworld.tar.gz](https://github.com/VCL-HNU/VTR/releases/download/self-trained-weights-v1/pi0_metaworld.tar.gz) | LoRA adapter at step 28,000, processors, statistics, and training configuration |

DP LIBERO is split into three parts because of GitHub's per-asset size limit. Run the following commands from the repository root to download, verify, and extract the archives under `weights/`:

```bash
mkdir -p downloads/self-trained-weights
cd downloads/self-trained-weights
base=https://github.com/VCL-HNU/VTR/releases/download/self-trained-weights-v1
for name in dp_libero.tar.gz.part01 dp_libero.tar.gz.part02 dp_libero.tar.gz.part03 \
            dp_metaworld.tar.gz pi0_metaworld.tar.gz \
            ARCHIVES.sha256 SELF_TRAINED_WEIGHTS.sha256; do
  curl -fL --retry 3 -O "$base/$name"
done
sha256sum -c ARCHIVES.sha256
cd ../..
cat downloads/self-trained-weights/dp_libero.tar.gz.part* | tar -xz
tar -xzf downloads/self-trained-weights/dp_metaworld.tar.gz
tar -xzf downloads/self-trained-weights/pi0_metaworld.tar.gz
sha256sum -c downloads/self-trained-weights/SELF_TRAINED_WEIGHTS.sha256
python3 tools/prepare_assets.py
```

You may download and extract only the assets for a needed model. `ARCHIVES.sha256` checks the archives and split parts; `SELF_TRAINED_WEIGHTS.sha256` checks the 11 extracted original files and agrees with their entries in `WEIGHTS.sha256`. π₀ MetaWorld also requires the public base model and PaliGemma tokenizer above. Back up existing files with the same names before extraction.

You can also train on public data using [TRAINING.md](TRAINING.md) and point `paths.local.json` to the new output. A new training run is not expected to reproduce the historical checkpoint hashes.

The FastWAM directory needs `model.safetensors`, `Wan2.2_VAE.safetensors`, `models_t5_umt5-xxl-enc-bf16.safetensors`, the `google/umt5-xxl/` tokenizer, and the associated configurations and statistics. See `WEIGHTS.sha256` for the exact file list and hashes. Model paths can be relative to the repository root or set in local `paths.local.json`.

The downloader verifies each public `.safetensors` file against the repository manifest. JSON metadata may differ from the original complete manifest because paths or formats were migrated; that does not imply a change to tensor weights.

If you already have the complete original reproduction package, copy its `weights/` directory into the clone. After placing all original files, verify them from the repository root with the command below. It also checks the original JSON and reads about 51.5 GiB of model data:

```bash
sha256sum -c WEIGHTS.sha256
```

`pi0_root` in `paths.local.json` is only used to recognize historical paths in JSON metadata. That old directory need not exist, and the field need not point to the new repository location. `tools/prepare_assets.py` creates runtime paths and weight links for the current machine.
