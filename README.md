# VTR：Adaptive Action Chunking via Velocity Trends for Robotic Manipulation

Adaptive Action Chunking via Velocity Trends for Robotic Manipulation。

面向 **Linux x86_64 + NVIDIA GPU** 服务器。提供 DP 训练、π₀ 微调、FastWAM 可选微调，以及固定动作块、VTR、PACE、AutoHorizon、AAC、消融和计时评测。VTR 是推理期调度器，无需重新训练策略；当前整条候选序列扫描逻辑保持原实现。

**模型权重和数据集不提交到Git源代码历史。** 自训练DP权重和π₀ MetaWorld适配器已通过 [GitHub Releases](https://github.com/VCL-HNU/VTR/releases/tag/self-trained-weights-v1) 单独发布；自训练与第三方公开权重的下载、解压和校验命令见 [WEIGHTS.md](WEIGHTS.md)，公开训练数据和完整训练步骤见 [TRAINING.md](TRAINING.md)。推理前须先准备对应模型。

**运行前选择空闲的 NVIDIA GPU，并将`--gpu 4`改为该卡编号。统一计时实验必须独占同一张RTX A6000，全程不要与其他推理或训练并行。**

以下命令分别独立运行，使用1线程、CPU核心24和25；按实际分配修改CPU编号。启动器自动准备本包路径，输出保存到`outputs/<实验名>/<时间>/`。

**每条推理命令都会自动统计并输出本次结果：四类任务成功率、总成功率、成功局数、完成进度和状态。** 统计保存到本次目录的`aggregate_summary.json`，结果表同时显示在终端并写入`launcher.log`。原始逐局记录和评测器自身的结果文件继续保留，无需另外执行统计命令。普通推理约每15秒更新一次；统一计时在测量结束后汇总各方法的结果，避免统计干扰计时。只汇总本次运行，不执行跨实验对比。

π₀在LIBERO上的固定动作块仅运行固定50步。其余推理参数、随机种子、权重和评测局数沿用当前配置。环境安装说明见[ENVIRONMENT.md](ENVIRONMENT.md)。

## 首次配置

```bash
git clone https://github.com/VCL-HNU/VTR.git
cd VTR
cp paths.example.json paths.local.json
```

按[ENVIRONMENT.md](ENVIRONMENT.md)建立三个独立环境，并把 `paths.local.json` 中三个 `*_python` 字段改为本机解释器的绝对路径。模型权重单独提供，未上传到 GitHub；按[WEIGHTS.md](WEIGHTS.md)准备 `weights/` 后再运行下列命令。`paths.local.json`、权重、运行缓存和推理输出均被 Git 忽略。已有本地配置时保留原文件。

```bash
python3 tools/prepare_assets.py
python3 tools/check_environment.py
```

仅检查代码包，无需安装三个模型环境或下载权重：

```bash
python3 tools/verify_bundle.py
python3 run.py --list
python3 run.py pi0_libero_vtr --dry-run
```

下载公开资产（使用已安装 `huggingface_hub` 的 π₀ 环境；这里只在你执行命令时下载）：

```bash
PI0_PY="$PWD/runtime/envs/vtr_pi0/bin/python"
"$PI0_PY" tools/download_public.py pi0_libero
"$PI0_PY" tools/download_public.py tokenizer
# 可选：FastWAM 和 MetaWorld 基础模型
"$PI0_PY" tools/download_public.py fastwam
"$PI0_PY" tools/download_public.py pi0_base
```

公开模型下载固定版本，并复制本仓库归档的模型与处理器配置。MetaWorld的4维状态/动作接口由训练/适配器配置提供，基础模型保留32维填充接口。下载后执行 `python3 tools/prepare_assets.py`。资产准备支持只放齐某个实验所需权重，不要求先取得全部模型。PaliGemma 若提示无权限，需先在模型页面接受条款并用 `huggingface-cli login` 登录。

## 训练与公开数据

| 用途 | 公开数据入口 | 本仓库训练入口 |
|---|---|---|
| DP LIBERO | [官方 LIBERO HDF5 数据集](https://github.com/Lifelong-Robot-Learning/LIBERO#datasets) | `train.py dp_libero` |
| DP MetaWorld / π₀ MetaWorld | [LeRobot MetaWorld MT50](https://huggingface.co/datasets/lerobot/metaworld_mt50) | `train.py dp_metaworld` / `pi0_metaworld` |
| π₀ LIBERO / 可选 FastWAM 微调 | [HuggingFaceVLA LIBERO](https://huggingface.co/datasets/HuggingFaceVLA/libero) | `train.py pi0_libero` / `fastwam_libero` |

DP 超参数由原实验检查点提取：LIBERO 15轮、MetaWorld 60轮，均使用最后 EMA 权重；π₀ MetaWorld 保存第28000步适配器用于评测。训练代码包含按回合划分验证集、任务均衡采样、MetaWorld成功轨迹筛选与填充标签掩码、EMA、检查点和续训。数据转换、训练命令、公开模型父检查点与新权重接入评测步骤统一见 **[TRAINING.md](TRAINING.md)**。

原始筛选后的回合ID未随旧检查点归档，新训练流程会保存 `split.json`，便于之后核对；公开数据版本变化不应被当成同一份训练划分。FastWAM可选微调示例独立于其公开检查点的原始训练配方。

## 运行前验证

完成对应环境和权重配置后，先运行一任务一回合检查，再启动下方完整实验：

```bash
python3 tools/prepare_assets.py
python3 tools/check_environment.py
python3 tools/validate_cli.py
python3 run.py pi0_libero_vtr --gpu 0 --threads 1 --smoke
python3 run.py dp_libero_fixed20 --gpu 0 --threads 1 --smoke
python3 run.py fastwam_libero_fixed30 --gpu 0 --threads 1 --smoke
```

`--smoke` 仅用于检查模型加载、仿真和结果写入，不是论文结果。普通推理可用兼容的NVIDIA GPU；下方统一计时实验强制独占RTX A6000。CPU核编号通过 `lscpu` 核对，机器没有24、25号核时修改或省略 `--cpus`。

仓库附带 Linux CPU 自动检查：代码哈希、17个评测入口、VTR/消融配置、数据窗口和掩码、一次小模型训练、EMA检查点加载推理及续训。GPU仿真与完整训练需在目标服务器执行上述命令验证。

## LIBERO：DP

```bash
# 固定20
python3 run.py dp_libero_fixed20 --gpu 4 --threads 1 --cpus 24,25

# VTR
python3 run.py dp_libero_vtr --gpu 4 --threads 1 --cpus 24,25
```

## LIBERO：FastWAM

```bash
# 固定30
python3 run.py fastwam_libero_fixed30 --gpu 4 --threads 1 --cpus 24,25

# VTR
python3 run.py fastwam_libero_vtr --gpu 4 --threads 1 --cpus 24,25
```

## LIBERO：π₀

```bash
# 固定50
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

## LIBERO：π₀统一计时（必须使用空闲A6000）

同一个推理进程共用一份常驻π₀权重，在相同任务、初态和种子下，按轮换顺序执行固定50、PACE、AutoHorizon、AAC、VTR五种方法并记录时间。每种方法40任务×50局，总计10000局。

**必须在空闲的 NVIDIA RTX A6000 上运行。** 入口自动检查卡型、GPU进程、利用率和显存占用；卡不空闲时拒绝启动，运行中检测到其他GPU进程时中止计时。不要并行启动五个方法。

计时包含预处理、策略推理、动作块选择、仿真步进和GPU渲染；排除模型加载、环境重置、预热和文件写入。每种方法先预热3次。运行时直接保存逐局时间和`timing_summary.json`，无需再执行处理命令。

```bash
python3 run.py pi0_libero_timing --gpu 4 --threads 1 --cpus 24,25
```

## LIBERO：π₀ VTR消融

```bash
# 单EWMA
python3 run.py pi0_libero_ablation_single_ewma --gpu 4 --threads 1 --cpus 24,25

# 无截断
python3 run.py pi0_libero_ablation_without_lookahead_truncation --gpu 4 --threads 1 --cpus 24,25

# 无动态映射
python3 run.py pi0_libero_ablation_without_dynamic_chunk_size_mapping --gpu 4 --threads 1 --cpus 24,25
```

## MetaWorld：π₀

```bash
# 固定50
python3 run.py pi0_metaworld_fixed50 --gpu 4 --threads 1 --cpus 24,25

# VTR
python3 run.py pi0_metaworld_vtr --gpu 4 --threads 1 --cpus 24,25
```

## MetaWorld：DP

```bash
# 固定20
python3 run.py dp_metaworld_fixed20 --gpu 4 --threads 1 --cpus 24,25

# VTR
python3 run.py dp_metaworld_vtr --gpu 4 --threads 1 --cpus 24,25
```
