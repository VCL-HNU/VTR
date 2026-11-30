# 环境与模型资产

## 三个隔离环境

不要把三套依赖装进同一个环境。DP的旧PyTorch环境负责DP网络；MetaWorld模拟器通过socket子进程运行在π₀环境中。这是原实验的兼容方式。

| 项目 | DP | π₀ / PACE / AutoHorizon / AAC | FastWAM |
|---|---|---|---|
| Python | 3.9.18 | 3.11.16 | 3.12.14 |
| PyTorch | 1.12.1，Conda CUDA 11.6 | 2.7.1+cu128 | 2.11.0+cu128 |
| Torchvision | 0.13.1 | 0.22.1+cu128 | 0.26.0+cu128 |
| NumPy | 1.23.3 | 2.2.6 | 2.2.6 |
| MuJoCo | 3.3.7 | 3.8.1 | 3.8.1 |
| Robosuite | 1.4.0 | 1.4.0 | 1.4.0 |
| LeRobot | 不使用 | 本包0.4.4源码 | 本包0.6.2源码 |
| Transformers | 不用于DP推理 | 本包修改后的4.53.3 | 5.5.4 |
| PEFT | 不使用 | 0.21.0 | 不使用 |
| Diffusers | 0.11.1 | 0.35.2 | 0.39.0 |

表格是整理当日已安装环境的版本，不是假定的历史锁定环境。完整版本见各环境的 `versions.json`。新建环境使用本包 `environments/` 中的锁定清单和 `setup_env.sh`。安装器只支持Linux x86_64；不以Windows原生运行为目标。

DP安装清单已修复Numba/llvmlite冲突：`numba==0.56.4`搭配`llvmlite==0.39.1`，与Conda锁内构建一致。原服务器的pip清单另存为 `environments/dp/requirements-snapshot.txt`，用于留档；安装器使用精简的 `requirements-pip.txt`，不再安装与本包推理/训练无关的服务器工具。安装末尾会运行 `pip check`，依赖冲突会使安装失败，不能跳过后继续当作成功环境。

## 本机路径配置

首次克隆后执行 `cp paths.example.json paths.local.json`，并将三个 `*_python` 字段改为本机三个环境的解释器绝对路径。已有可用环境时可以直接填写现有解释器，无须重新安装。入口使用完整Python路径，因此无须先 `conda activate`。

`paths.local.json` 是本机配置，不提交到 GitHub；`paths.example.json` 是公开模板。

## 使用Conda新建

安装脚本按以下步骤建立环境；如果复用已有环境，可以跳过安装。

```bash
cd /absolute/path/to/VTR
source "$(conda info --base)/etc/profile.d/conda.sh"

bash setup_env.sh dp
bash setup_env.sh pi0
bash setup_env.sh fastwam
```

脚本分别建立 `runtime/envs/vtr_dp`、`runtime/envs/vtr_pi0`、`runtime/envs/vtr_fastwam`。DP通过pytorch/conda-forge安装Python3.9、PyTorch1.12.1、Torchvision0.13.1和CUDA11.6运行库，再补齐核心pip包；π₀创建Python3.11环境、FastWAM创建Python3.12环境，各自安装pip清单。原 `conda-explicit-linux-64.txt` 与版本快照保留用于核对旧服务器，默认安装器不再复刻其中所有无关组件。安装需要软件源连接。

π₀的修改版Transformers与LeRobot使用本包源码，`--no-deps`安装，保留记录中的版本组合。FastWAM使用另一份LeRobot源码；不要用其Transformers 5.x替换π₀的Transformers。复制的LIBERO模块由启动器加入 `PYTHONPATH`，分别保持DP原版与两个环境中的hf-libero实现。

安装后编辑 `paths.local.json` 的三个 `*_python` 字段，例如：

```json
{
  "dp_python": "/absolute/path/to/VTR/runtime/envs/vtr_dp/bin/python",
  "pi0_python": "/absolute/path/to/VTR/runtime/envs/vtr_pi0/bin/python",
  "fastwam_python": "/absolute/path/to/VTR/runtime/envs/vtr_fastwam/bin/python"
}
```

这是需修改的三个字段示例；保留文件内其余模型路径字段。然后运行：

```bash
python3 tools/prepare_assets.py
python3 tools/check_environment.py
```

## 系统组件与无sudo使用

当前服务器已有NVIDIA驱动、`xvfb-run`、`Xvfb`、`xauth`、`taskset`和GLX/EGL支持，不需要sudo。`environments/system.json`记录了整理时的可执行文件路径、显卡和驱动版本。

```bash
nvidia-smi
command -v xvfb-run Xvfb xauth taskset
```

π₀和DP入口在Xvfb中使用GLX/GLFW；FastWAM保持原来的EGL后端。Linux主机必须提供对应的OpenGL运行库。更换机器时应先确认能创建模拟器，再加载模型；Conda能提供Python依赖，NVIDIA驱动仍由主机提供。若没有系统的Xvfb/xauth，可以在有权限的Conda环境中提供这些程序，或者使用管理员预装的版本；本包不执行apt/sudo，也不改系统驱动。不要把缺失的EGL/GLX支持简单当成数据或模型错误。

Robosuite 1.4默认把日志写到固定的`/tmp/robosuite.log`，本机该文件属于其他账号。入口只在自身进程内将这个日志路径改到本次输出目录，避免权限冲突；不改动共享临时文件、已安装库或模拟器控制逻辑。

## 需要单独准备的模型资产

| `paths.local.json`字段 | 本实验使用的资产 |
|---|---|
| `dp_libero_checkpoint` | `weights/dp_libero/checkpoints/latest.ckpt`，原lib20模型15轮训练的最后EMA权重，非30/40步模型 |
| `dp_metaworld_checkpoint` | `weights/dp_metaworld/checkpoints/latest.ckpt`，原20new模型60轮训练的最后EMA权重 |
| `pi0_libero_checkpoint` | `weights/pi0_libero/`，原v044完整模型和预/后处理统计 |
| `pi0_metaworld_checkpoint` | `weights/pi0_metaworld/`，第28000步LoRA适配器及处理器统计 |
| `pi0_base` | `weights/pi0_base/`，π₀ MetaWorld适配器依赖的完整基础模型 |
| `pi0_tokenizer` | `weights/paligemma_tokenizer/`，包含`tokenizer.model`、Tokenizer配置 |
| `pi0_root` | 仅用于识别、改写旧JSON内的历史路径，不要求该目录仍然存在 |
| `fastwam_checkpoint` | `weights/fastwam/`，包含策略、Wan VAE、UMT5文本编码器和Tokenizer |

π₀ LIBERO检查点配置记录的模型来源是 `pepijn223/pi0_libero_finetuned_extra2`。本包复用现有本地副本和统计量，不会自动寻找名字相似的模型代替它。π₀ MetaWorld模型以本地 `pi0_base` 加第28000步适配器组成；只提供适配器不够。

FastWAM来源配置为 `ZibinDong/fastwam_libero_uncond_2cam224`，目录至少需要模型配置、`model.safetensors`、`Wan2.2_VAE.safetensors`、`models_t5_umt5-xxl-enc-bf16.safetensors`、`google/umt5-xxl/` Tokenizer及预/后处理配置和统计。`local_wan.py`保留原Wan VAE与文本编码器的加载逻辑：冻结文本编码器留在CPU，提示词嵌入缓存，策略与VAE使用GPU。

公开仓库不含 `weights/`。公开模型下载链接、命令与校验方式见 [WEIGHTS.md](WEIGHTS.md)；原模型文件哈希保留在 `WEIGHTS.sha256`。本包不包含训练数据或历史推理结果；公开数据下载及新补的训练代码流程见 [TRAINING.md](TRAINING.md)。

`prepare_assets.py`在 `runtime/assets/` 中为已存在的权重生成适用于当前包位置的JSON和运行时链接，修复迁移后的路径。缺少无关实验权重不会阻止其他入口；启动器检查所选实验必需的模型，缺失时明确提示。DP MetaWorld需要的任务ID映射文件也已附带。三个LIBERO包的共享资源链接亦由该脚本重建。

迁移本地完整副本时保留 `weights/`，修改三个Python环境路径，再运行 `python3 tools/prepare_assets.py`，它会重建当前包位置对应的运行配置和链接。保留 `runtime/envs/` 中已安装的环境。权重字段已使用相对路径，不必逐个修改。不要把不同基础模型当成同一权重。

## 计算资源与确定性

π₀ LIBERO VTR及三个消融默认每进程Torch/OMP/MKL线程1，其余入口默认4，OpenBLAS线程1。CPU核范围可以通过 `--cpus`限定。FastWAM的CPU文本编码器需要额外主存；π₀ MetaWorld加载基础模型和适配器时的显存峰值高于稳定推理值。AAC一次采样8条动作轨迹，显存需求也更高。使用 `nvidia-smi`选择有足够空间的卡，启动器不会停止别人的进程。

LIBERO每模型固定/VTR配对使用同一权重、初态索引及各自协议；FastWAM的400/700步预算和30步稳定阶段与π₀/DP不同。MetaWorld采用原实验的环境重置流程，不会自动替换为后来新增的成对初态评测。线程/硬件/库版本与随机数调用顺序会影响数值重跑；这份包提供可核对的代码和参数，不承诺逐回合结果在任意机器上逐位一致。
