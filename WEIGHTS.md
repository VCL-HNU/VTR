# 模型来源、下载与校验

GitHub 仓库只包含复现代码、环境清单、配置和模拟器资源，不包含约 51.5 GiB 的模型文件。启动器不自动下载模型。运行前须将与原实验相同的模型及其处理器、统计量放到以下位置；仅换成名字相似的模型不能复现同一实验。

| 位置 | 内容 |
|---|---|
| `weights/dp_libero/checkpoints/latest.ckpt` | DP LIBERO 固定20模型，15轮训练的最后EMA权重 |
| `weights/dp_metaworld/checkpoints/latest.ckpt` | DP MetaWorld 20new模型，60轮训练的最后EMA权重 |
| `weights/pi0_libero/` | π₀ LIBERO v044完整模型、预/后处理配置与统计量 |
| `weights/pi0_metaworld/` | π₀ MetaWorld第28000步LoRA适配器、处理器与统计量 |
| `weights/pi0_base/` | 上述MetaWorld适配器依赖的完整基础模型 |
| `weights/paligemma_tokenizer/` | `tokenizer.model`和Tokenizer配置 |
| `weights/fastwam/` | FastWAM策略、Wan VAE、UMT5文本编码器、Tokenizer及处理器统计 |

## 公开权重下载

| 资产 | 可用公开链接 | 本仓库位置 |
|---|---|---|
| π₀ LIBERO v0.4.4 | [lerobot/pi0_libero_finetuned_v044](https://huggingface.co/lerobot/pi0_libero_finetuned_v044)；旧名 `pepijn223/pi0_libero_finetuned_extra2` 已重定向到此处 | `weights/pi0_libero/` |
| π₀ MetaWorld 基础模型张量 | [lerobot/pi0_base](https://huggingface.co/lerobot/pi0_base) | `weights/pi0_base/` |
| π₀ LIBERO 继续微调的父模型 | [pepijn223/pi0_libero_finetuned_extra](https://huggingface.co/pepijn223/pi0_libero_finetuned_extra) | `weights/pi0_libero_parent/`，仅训练需要 |
| FastWAM策略、Wan VAE、UMT5编码器与Tokenizer | [ZibinDong/fastwam_libero_uncond_2cam224](https://huggingface.co/ZibinDong/fastwam_libero_uncond_2cam224) | `weights/fastwam/` |
| PaliGemma Tokenizer | [google/paligemma-3b-pt-224](https://huggingface.co/google/paligemma-3b-pt-224) | `weights/paligemma_tokenizer/` |

π₀ LIBERO、π₀基础模型，以及FastWAM的三个大张量文件的公开SHA-256已与原文件清单核对一致。仓库的 `tools/download_public.py` 固定这些模型的提交版本；只下载你指定的资产，不会由推理入口自动联网下载。

```bash
PI0_PY="$PWD/runtime/envs/vtr_pi0/bin/python"
"$PI0_PY" tools/download_public.py pi0_libero
"$PI0_PY" tools/download_public.py pi0_base
"$PI0_PY" tools/download_public.py fastwam
"$PI0_PY" tools/download_public.py tokenizer
# 仅复训练π₀ LIBERO时下载其父模型：
"$PI0_PY" tools/download_public.py pi0_libero_parent
```

Tokenizer仅下载词表和Tokenizer配置，不会再下载整套PaliGemma视觉语言模型。访问受限时，请在公开模型页接受其条款，然后执行 `huggingface-cli login`。不要将访问令牌写入本仓库。

下载器会复制 `configs/pretrained/` 中归档的模型及处理器配置到对应模型目录。MetaWorld的4维状态/动作接口由训练配置或已训练适配器的config提供，基础模型保留标准32维填充接口；公开基础模型仍需经过MetaWorld微调才能用于该实验。Tokenizer历史路径由 `prepare_assets.py` 迁移为本机路径。

## 自训练权重：后续单独发布

DP LIBERO、DP MetaWorld和π₀ MetaWorld第28000步LoRA适配器不是上述公开基座文件，当前尚无本项目公开下载地址。此次先发布代码，不上传这些权重。获取后按上表放置；也可以依照 [TRAINING.md](TRAINING.md) 从公开数据训练，并在 `paths.local.json` 指向新输出。重新训练不保证得到与历史检查点相同的文件哈希。

FastWAM目录需包含 `model.safetensors`、`Wan2.2_VAE.safetensors`、`models_t5_umt5-xxl-enc-bf16.safetensors`、`google/umt5-xxl/` Tokenizer及配置、统计量。精确文件清单及SHA-256见 `WEIGHTS.sha256`，目录可相对仓库根目录放置，也可在本机 `paths.local.json` 中修改各模型路径。

下载器会逐个校验本仓库清单中的公开 `.safetensors` 文件。JSON元数据为了迁移路径或格式可能与原完整清单不同，这不等于张量权重变化。

若已有本地原始完整复现包，将其 `weights/` 复制到克隆目录即可。放齐所有原始文件后，可在仓库根目录执行以下命令核对原始文件（包括原JSON；会读取全部约51.5 GiB模型数据）：

```bash
sha256sum -c WEIGHTS.sha256
```

`paths.local.json` 中的 `pi0_root` 仅用于识别历史JSON中的旧路径，不要求该历史目录存在；无需将它改成新的仓库目录。`tools/prepare_assets.py`会生成当前机器可用的运行时路径和权重链接。
