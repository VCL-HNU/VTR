# VTR：LIBERO / MetaWorld 推理复现

**运行前选择空闲的 NVIDIA RTX A6000，并将`--gpu 4`改为该卡编号。计时实验必须独占同一张A6000，全程不要与其他推理或训练并行。**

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
