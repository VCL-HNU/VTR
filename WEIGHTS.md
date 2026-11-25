# 模型文件（单独提供）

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

现有配置记录的模型来源：π₀ LIBERO为 `pepijn223/pi0_libero_finetuned_extra2`，FastWAM为 `ZibinDong/fastwam_libero_uncond_2cam224`。这些来源名称不代表任意版本都与原实验文件相同，以本仓库的文件校验值为准。自训练DP检查点和MetaWorld适配器的下载地址尚未提供；需要先取得原实验文件。

FastWAM目录需包含 `model.safetensors`、`Wan2.2_VAE.safetensors`、`models_t5_umt5-xxl-enc-bf16.safetensors`、`google/umt5-xxl/` Tokenizer及配置、统计量。精确文件清单及SHA-256见 `WEIGHTS.sha256`，目录可相对仓库根目录放置，也可在本机 `paths.local.json` 中修改各模型路径。

若已有本地完整复现包，将其 `weights/` 复制到克隆目录即可。放齐文件后，可在仓库根目录执行以下命令核对原始文件（会读取全部约51.5 GiB模型数据）：

```bash
sha256sum -c WEIGHTS.sha256
```

`paths.local.json` 中的 `pi0_root` 仅用于识别历史JSON中的旧路径，不要求该历史目录存在；无需将它改成新的仓库目录。`tools/prepare_assets.py`会生成当前机器可用的运行时路径和权重链接。
