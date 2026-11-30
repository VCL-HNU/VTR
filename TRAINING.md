# 公开数据、训练与权重接入

## 环境与范围

先按 [ENVIRONMENT.md](ENVIRONMENT.md) 创建独立 Linux 环境并设置 `paths.local.json`。VTR 本身无需训练；训练产生策略权重后，固定块与 VTR 使用同一策略进行评测。当前发布代码、配置和下载入口，数据、模型及生成的训练输出均被 Git 忽略。

```bash
DP_PY="$PWD/runtime/envs/vtr_dp/bin/python"
PI0_PY="$PWD/runtime/envs/vtr_pi0/bin/python"
FASTWAM_PY="$PWD/runtime/envs/vtr_fastwam/bin/python"
```

`configs/training/dp_*.json` 的网络、噪声调度、学习率、批量和轮数来自原检查点。数据读取、训练循环和保存流程为本次补齐的可迁移实现；原始数据缓存、训练日志及回合ID划分未归档，重新训练不应声称逐位重建历史权重。原 MetaWorld DP 实验记录保留2218条训练、247条验证轨迹；本流程根据指定公开版本中的 `next.success` 筛选并按任务划分10%验证回合，以实际生成的 `manifest.json`、`split.json` 为准。

## 1. 下载公开训练数据

### DP LIBERO：官方 HDF5

使用 [LIBERO 官方下载说明](https://github.com/Lifelong-Robot-Learning/LIBERO#datasets) 或其 [Hugging Face 官方原始数据集合](https://huggingface.co/datasets/yifengzhu-hf/LIBERO-datasets)。可直接用本包下载器仅下载四套评测任务的原始HDF5：

```bash
"$PI0_PY" tools/download_public.py libero_hdf5
```

DP需要四套评测任务对应的40个 `*_demo.hdf5` 文件，下载器选取 `libero_spatial`、`libero_object`、`libero_goal`、`libero_10`，保存到 `datasets/libero_hdf5/`。转换器按本包评测任务顺序查找确切文件名，缺文件或出现重名会报错。HDF5版与下面的LeRobot版不是相同文件格式，不要混用目录。

### MetaWorld MT50 与 LeRobot LIBERO

当前固定的公开版本写入训练配置和下载器，避免浮动 `main` 影响数据来源：

```bash
"$PI0_PY" tools/download_public.py metaworld
"$PI0_PY" tools/download_public.py libero
```

- MetaWorld：[lerobot/metaworld_mt50](https://huggingface.co/datasets/lerobot/metaworld_mt50)，版本 `b46a1c185a2368660650a82ac5a5083a56722f48`，保存到 `datasets/metaworld/`。
- LIBERO：[HuggingFaceVLA/libero](https://huggingface.co/datasets/HuggingFaceVLA/libero)，版本 `86958911c0f959db2bbbdb107eb3e17c5f9c798e`，保存到 `datasets/libero_lerobot/`。

这些版本是本次补齐流程时核实的公开快照，不代表旧实验曾固定这些提交。目录应包含 `meta/info.json`、`data/` 和元数据列出的图像/视频文件。数据下载不需要把文件提交到 GitHub。

## 2. 转换DP数据

LIBERO原始HDF5在DP环境转换；MetaWorld LeRobot数据在π₀环境转换，以避免把新版数据栈装进DP旧PyTorch环境。

```bash
"$DP_PY" -m training.prepare_data libero \
  --source datasets/libero_hdf5 --output datasets/dp_libero

"$PI0_PY" -m training.prepare_data metaworld \
  --source datasets/metaworld --output datasets/dp_metaworld
```

转换保留每个回合边界，输出内存映射数组与 `manifest.json`；不额外翻转图像。MetaWorld只保留带明确成功标签的回合，并按 `assets/task_descriptions.json` 将指令映射到本包评测使用的50维任务ID，不直接依赖上游可能变化的任务索引。若公开数据中的指令改名，转换器明确报错，可用 `--task-map mapping.json` 提供“指令字符串→本包任务ID”的显式映射。

验证集按回合划分，统计量仅由训练回合计算。时间窗口不跨回合；缺失的起始/末尾帧用该回合边界帧填充，MetaWorld损失通过 `valid_mask` 排除填充动作标签。完整映射与划分可在输出的 `manifest.json`、`split.json` 中复查。

## 3. 训练DP

```bash
# 原检查点配置：LIBERO 15 epochs，batch 256，horizon 24，执行20步
python3 train.py dp_libero --dataset-root datasets/dp_libero \
  --output outputs/train/dp_libero --gpu 0

# 原检查点配置：MetaWorld 60 epochs，batch 128，horizon 24，执行20步
python3 train.py dp_metaworld --dataset-root datasets/dp_metaworld \
  --output outputs/train/dp_metaworld --gpu 0
```

可用 `--batch-size`、`--num-workers`、`--epochs`调整资源占用；这些改动记录在输出配置中，影响训练设置。首次运行先用新目录做训练检查：

```bash
python3 train.py dp_metaworld --dataset-root datasets/dp_metaworld \
  --output outputs/train/dp_smoke --gpu 0 --batch-size 2 --num-workers 0 --max-steps 2
```

模型输出 `checkpoints/latest.ckpt`，包含 `cfg`、`model`、`ema_model`、优化器和随机数状态，兼容本仓库现有DP评测器。续训沿用相同配置和数据目录，恢复到已保存的下一轮；以 `--max-steps` 截断的检查仅用于排错，不承诺在半轮位置逐批精确恢复。

```bash
python3 train.py dp_metaworld --dataset-root datasets/dp_metaworld \
  --output outputs/train/dp_metaworld --gpu 0 \
  --resume outputs/train/dp_metaworld/checkpoints/latest.ckpt
```

## 4. π₀ 微调

公开父模型与Tokenizer下载见 [WEIGHTS.md](WEIGHTS.md)。LIBERO归档配置是在 `pepijn223/pi0_libero_finetuned_extra` 上继续微调10000步；MetaWorld使用基础模型做LoRA微调。接口配置和归档超参数已保存在 `configs/training/pi0_*.json`，不依赖将权重文件提交到仓库。

```bash
"$PI0_PY" tools/download_public.py pi0_libero_parent
"$PI0_PY" tools/download_public.py pi0_base
"$PI0_PY" tools/download_public.py tokenizer

python3 train.py pi0_libero --dataset-root datasets/libero_lerobot \
  --output outputs/train/pi0_libero --gpu 0 \
  --checkpoint weights/pi0_libero_parent --tokenizer weights/paligemma_tokenizer

# 完成30000步，同时按2000步保存；论文推理使用第28000步适配器
python3 train.py pi0_metaworld --dataset-root datasets/metaworld \
  --output outputs/train/pi0_metaworld --gpu 0 \
  --checkpoint weights/pi0_base --tokenizer weights/paligemma_tokenizer
```

MetaWorld归档设置：seed42、batch64、学习率2.5e-5、LoRA主rank32/语言模型rank16，目标层、完整训练模块和scheduler参数见配置。启用 `use_policy_training_preset` 时使用策略的optimizer/scheduler预设，并将最终实际值保存到 `training_config.json`。新入口使用本地LeRobot数据读取，默认随机打乱；旧记录中的streaming模式未在新循环中复刻。训练会保存处理器与当前数据统计，避免推理时丢失归一化信息。

第一次检查可加 `--steps 2 --batch-size 1 --num-workers 0` 并使用独立输出目录；内存/显存需要满足对应模型训练要求，不能用推理显存需求估计全参数微调开销。完整LIBERO微调通常需要大显存GPU；资源不足可减小batch，这会改变设置。

每个检查点位于 `checkpoints/028000/pretrained_model/` 一类目录中。LoRA目录包含适配器、config、预/后处理器与统计量，并依赖初始基础模型。续训参数 `--resume outputs/train/pi0_metaworld/checkpoints/028000` 恢复模型、优化器与步数；数据迭代器重新开始一轮，不承诺与不中断训练逐样本相同。

## 5. FastWAM可选微调

论文推理使用公开FastWAM检查点，无需先训练。仓库另提供使用本地Wan组件的全参数微调入口，便于后续研究；默认batch1、10000步是新补的可运行示例，**不是公开检查点的原始训练配方**。原始模型训练请参阅 [FastWAM 上游代码](https://github.com/yuantianyuan01/FastWAM) 和 [公开模型卡](https://huggingface.co/ZibinDong/fastwam_libero_uncond_2cam224)。

```bash
"$PI0_PY" tools/download_public.py fastwam
python3 train.py fastwam_libero --dataset-root datasets/libero_lerobot \
  --output outputs/train/fastwam_libero --gpu 0 --checkpoint weights/fastwam \
  --batch-size 1 --steps 10000
```

未来图像序列与动作序列由FastWAM的delta时间索引读取，不把单张图像重复为训练目标。Wan VAE及冻结文本编码器保持与评测相同的本地组件来源；保存的 `pretrained_model` 通过相对链接引用初始检查点的这些组件，避免每次保存重复14GB文件。评测时保留初始检查点；单独迁移训练目录时需一并携带/解引用这些链接。训练显存需求远高于推理，该大模型训练路径需要在实际GPU服务器验证。

## 6. 接入评测

只修改本机 `paths.local.json` 对应字段，避免覆盖原始权重。例如：

```json
{
  "dp_libero_checkpoint": "outputs/train/dp_libero/checkpoints/latest.ckpt",
  "dp_metaworld_checkpoint": "outputs/train/dp_metaworld/checkpoints/latest.ckpt",
  "pi0_metaworld_checkpoint": "outputs/train/pi0_metaworld/checkpoints/028000/pretrained_model"
}
```

上面是字段修改示例，请保留原文件其余字段。π₀ LIBERO和FastWAM同理指向各自 `pretrained_model` 目录。然后：

```bash
python3 tools/prepare_assets.py
python3 run.py dp_metaworld_fixed20 --gpu 0 --threads 1 --smoke
python3 run.py dp_metaworld_vtr --gpu 0 --threads 1 --smoke
```

新训练权重不匹配 `WEIGHTS.sha256` 属于正常情况；该清单用于核验原实验文件。固定块/VTR配对必须使用同一份权重，避免把重新训练差异归因于调度器。这里覆盖仿真策略训练；实机数据与硬件采集流程不包含在本次公开数据训练管线中。
