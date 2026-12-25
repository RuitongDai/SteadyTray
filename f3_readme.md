# F3 训练与回放

## 环境配置（Conda）

已有可用的 `steadytray` 环境，直接跳到[每次打开终端](#每次打开终端)。以下按本机 Ubuntu 22.04 和 RTX 5090 的配置安装。用 Conda 管理 Python 环境，在环境内用 `python -m pip` 安装仿真和训练依赖。

### 1. 准备代码和系统依赖

先安装 Miniconda 或 Anaconda，确认 `nvidia-smi` 能识别显卡。新机器可用以下命令准备两个同级仓库。若已克隆某个仓库，跳过对应的 `git clone`。

```bash
nvidia-smi
sudo apt update
sudo apt install -y git git-lfs cmake build-essential
git lfs install
mkdir -p ~/Projects
cd ~/Projects
git clone https://github.com/AllenHuangGit/IsaacLab_SteadyTray.git
git clone https://github.com/RuitongDai/SteadyTray.git
```

使用包含 F3 任务的 SteadyTray 和配套的 Isaac Lab 分支。本机的 `IsaacLab_SteadyTray` 版本为 2.1.1（提交 `3e14846`），提供观测延迟和延迟终止等功能。

### 2. 创建环境并安装 PyTorch 和 Isaac Sim

```bash
conda create -n steadytray python=3.10 pip -y
conda activate steadytray
python -m pip install --upgrade pip "setuptools<81" wheel toml requests
python -m pip install torch==2.7.0 torchvision==0.22.0 \
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install "isaacsim[all,extscache]==4.5.0.0" \
  --extra-index-url https://pypi.nvidia.com
```

### 3. 安装 Isaac Lab、RSL-RL 和 SteadyTray

保持 `steadytray` 环境处于激活状态。配套安装脚本会安装 Isaac Lab 扩展和 `rsl-rl-lib==2.3.3`。首次启动 Isaac Sim 时，按终端提示阅读许可协议。

```bash
cd ~/Projects/IsaacLab_SteadyTray
./isaaclab.sh --install rsl_rl

cd ~/Projects/SteadyTray
python -m pip install -e source/steadytray
python -m pip check
```

### 每次打开终端

训练和回放均从项目根目录运行。`--load_run` 根据当前目录查找日志。保留 `PYTHONPATH` 这一行，确保第三阶段能导入 `scripts.rsl_rl.adapter`。

```bash
conda activate steadytray
cd ~/Projects/SteadyTray
export PYTHONPATH="$PWD:$PWD/scripts/rsl_rl${PYTHONPATH:+:$PYTHONPATH}"
```

### 验证环境

首次安装后，先检查 GPU 和 Adapter 导入，再启动 Isaac Sim 列出任务。

```bash
python -c 'import torch, requests; print(torch.__version__, torch.version.cuda); print(torch.cuda.get_device_name(0))'
python -c 'from scripts.rsl_rl.adapter.on_policy_runner import AdapterOnPolicyRunner; print(AdapterOnPolicyRunner.__name__)'
python scripts/list_envs.py | grep 'F3-'
```

正常时会看到显卡名称、`AdapterOnPolicyRunner` 和下表中已注册的 F3 任务。首次训练后，可用以下命令查看本地训练记录。

```bash
ls -1 logs/rsl_rl/f3_locomotion/
```

## 训练路线

阶段 1、可选阶段 1\*、阶段 2、阶段 3 和阶段 4 已注册。F3 从阶段 1 起就使用[带双腕支架和 D435 Link 的 URDF](source/steadytray/steadytray/assets/model/F3/F3_tray_holder.urdf)，阶段 2 加入独立的空托盘，阶段 3 在托盘上放一个随机圆柱体，阶段 4 使用相机坐标系下的物体位姿蒸馏学生编码器。

**当前训练路线**　本机已有阶段 2 空托盘权重，可直接开始阶段 3 单物体教师训练。新机器若没有权重，从阶段 1 开始。

| 阶段 | 任务 ID | 初始权重 | 场景 |
| --- | --- | --- | --- |
| 1 | `F3-Pre-Locomotion` | 从头训练 | 平地行走，额外抑制双臂动作与探索 |
| 1\* 可选 | `F3-Locomotion` | 阶段 1 | 平地全身行走，去掉双臂额外正则项 |
| 2 | `F3-Steady-Tray` | 阶段 1 或 1\* | 双腕支架和独立的空托盘 |
| 3 | `F3-Steady-Object` | 阶段 2 | 单物体运输，训练 Transformer 教师编码器与 FiLM 适配器 |
| 4 | `F3-Steady-Object-Distillation` | 阶段 3 | 用相机坐标系下的物体观测蒸馏学生编码器 |

## 先回放已有的 F3 模型

本机已有下面这份预训练权重，可以直接指定文件，避免自动选到其他实验。

```bash
python scripts/rsl_rl/play.py --task F3-Pre-Locomotion \
  --checkpoint logs/rsl_rl/f3_locomotion/2026-12-21_18-05-05_pre_locomotion/model_9999.pt \
  --num_envs 1 --device cuda:0 --real-time
```

`play.py` 会在该次训练目录下写入 `exported/policy.pt` 和 `exported/policy.onnx`。回放同一目录下的其他 checkpoint 时会更新这两个文件。要保留多份导出结果，请先按迭代编号归档。

## 阶段 1　预训练行走

从头训练会创建新的运行目录。如果已有训练正在运行，想看效果时只执行回放命令。下面沿用本机已有实验的 4096 个环境和 10000 轮，首次检查可换成 `--num_envs 64 --max_iterations 5 --run_name smoke`。

```bash
python scripts/rsl_rl/train.py --task F3-Pre-Locomotion \
  --num_envs 4096 --max_iterations 10000 --seed 42 \
  --run_name pre_locomotion --device cuda:0 --headless
```

回放名称以 `_pre_locomotion` 结尾的最近一次训练，自动选择其中编号最大的 checkpoint。

```bash
python scripts/rsl_rl/play.py --task F3-Pre-Locomotion \
  --load_run '.*_pre_locomotion$' --num_envs 4 --device cuda:0 --real-time
```

从指定断点继续同一阶段。`--max_iterations 500` 表示本次再训练 500 轮，结果写入新目录。

```bash
python scripts/rsl_rl/train.py --task F3-Pre-Locomotion \
  --resume --load_run '2026-12-21_18-05-05_pre_locomotion$' \
  --checkpoint 'model_9999\.pt$' --run_name resume_pre_locomotion \
  --num_envs 4096 --max_iterations 500 --device cuda:0 --headless
```

## 阶段 1\*　全身行走微调（可选）

这里保留 28 维动作、465 维 Actor 输入和 480 维 Critic 输入。建议先检查预训练策略能否起步、转向和停步，再决定是否微调。

```bash
python scripts/rsl_rl/train.py --task F3-Locomotion \
  --resume --load_run '.*_pre_locomotion$' --run_name full_body \
  --num_envs 4096 --max_iterations 1000 --device cuda:0 --headless
```

```bash
python scripts/rsl_rl/play.py --task F3-Locomotion \
  --load_run '.*_full_body$' --num_envs 4 --device cuda:0 --real-time
```

## 阶段 2　空托盘微调

[环境配置](source/steadytray/steadytray/tasks/envs/f3_steady_tray_env_cfg.py)沿用 F3 的 28 维动作和 465 / 480 维 Actor / Critic 输入。托盘中心初始位置相对骨盆为 `(0.3345, 0, 0.2675)` 米，底面高出支撑板 1 毫米。[PPO 配置](source/steadytray/steadytray/tasks/agents/f3_rsl_rl_ppo_cfg.py)取消双臂额外正则项，环境保留较宽松的双臂姿态奖励，并加入托盘稳定和支架接触奖励。

### 从阶段 1 开始训练

下面指定本机已完成的阶段 1 权重，再训练 10000 轮。结果写入 `logs/rsl_rl/f3_locomotion/<时间戳>_steady_tray/`。

```bash
python scripts/rsl_rl/train.py --task F3-Steady-Tray \
  --resume --load_run '2026-12-21_18-05-05_pre_locomotion$' \
  --checkpoint 'model_9999\.pt$' --run_name steady_tray \
  --num_envs 4096 --max_iterations 10000 --device cuda:0 --headless
```

如需先做小规模检查，将上面的参数改为 `--num_envs 64 --max_iterations 2 --run_name tray_smoke`。如果已完成阶段 1\* 并希望从它开始，改用 `--load_run '.*_full_body$'`，同时移除 `--checkpoint` 以加载该次训练的最新权重。

### 回放阶段 2

阶段 2 保存首个 checkpoint 后，回放最近一次空托盘训练。

```bash
python scripts/rsl_rl/play.py --task F3-Steady-Tray \
  --load_run '.*_steady_tray$' --num_envs 4 --device cuda:0 --real-time
```

### 从阶段 2 断点续训

```bash
python scripts/rsl_rl/train.py --task F3-Steady-Tray \
  --resume --load_run '.*_steady_tray$' --run_name steady_tray \
  --num_envs 4096 --max_iterations 500 --device cuda:0 --headless
```

## 阶段 3　单物体教师策略

[环境配置](source/steadytray/steadytray/tasks/envs/f3_steady_object_env_cfg.py)沿用 F3 的 28 维动作和 465 维 Actor 输入，随机化圆柱体尺寸、质量、质心、摩擦和初始位置。物体信息来自仿真，加入噪声和延迟，无需相机。

[训练配置](source/steadytray/steadytray/tasks/agents/f3_rsl_rl_ppo_cfg.py)使用 `AdaptedActorCritic`。PPO 冻结阶段 2 的基础 Actor 和动作输出层，更新 Transformer、三层 FiLM、Critic 和动作标准差。编码器输入为 32 帧 × 114 维，输出 64 维。Critic 输入为 630 维观测加 64 维编码。

### 从阶段 2 开始训练

保留 `--resume` 才会加载阶段 2 权重。以下命令自动选择最近一次空托盘训练的最新权重，结果写入 `logs/rsl_rl/f3_locomotion/<时间戳>_object_teacher/`。

```bash
python scripts/rsl_rl/train.py --task F3-Steady-Object \
  --resume --load_run '.*_steady_tray$' --run_name object_teacher \
  --num_envs 2048 --max_iterations 10000 --device cuda:0 --headless
```

首次跨阶段加载时，核对日志中的 `Loading model checkpoint from` 和 `Frozen Actor (FROZEN)`。`Resumed training: False` 表示已用基础策略初始化，第三阶段从第 0 轮开始。小规模检查可改用 `--num_envs 64 --max_iterations 3 --run_name object_smoke`。

### 回放阶段 3

```bash
python scripts/rsl_rl/play.py --task F3-Steady-Object \
  --load_run '.*_object_teacher$' --num_envs 4 --device cuda:0 --real-time
```

回放教师时不会自动导出 JIT 和 ONNX。编码器类型以模型摘要中的 `Type: TRANSFORMER` 为准，回放脚本开头的 GRU 提示是固定文本。

### 从阶段 3 断点续训

选择 `_object_teacher` 目录后，日志应显示 `Resumed training: True`，并恢复优化器和迭代编号。

```bash
python scripts/rsl_rl/train.py --task F3-Steady-Object \
  --resume --load_run '.*_object_teacher$' --run_name object_teacher \
  --num_envs 2048 --max_iterations 500 --device cuda:0 --headless
```

## 查看日志与录制视频

在另一个已激活环境的终端运行 TensorBoard。

```bash
tensorboard --logdir logs/rsl_rl/f3_locomotion --port 6006
```

当前策略频率是 50 Hz。以下命令在无界面模式下录制约 10 秒，并将视频放到对应训练目录的 `videos/play/`。录制其他阶段时要同时更换 `--task` 和 `--load_run`。

```bash
python scripts/rsl_rl/play.py --task F3-Pre-Locomotion \
  --load_run '.*_pre_locomotion$' --num_envs 1 --device cuda:0 \
  --headless --video --video_length 500
```

### 如何选权重

- 阶段 1、1\*、2 和 3 共用 `logs/rsl_rl/f3_locomotion/`。当前配置每 500 轮保存一次，正常结束时还会保存最后一轮。
- `--load_run` 接受运行目录名的正则表达式。若有多个实验，按时间戳选择最近的匹配目录。要复现实验，请指定完整目录名并加 `$`。
- `train.py` 的 `--checkpoint` 匹配所选运行目录中的文件名。`play.py` 的 `--checkpoint` 直接接文件路径。两者用法不同。
- 阶段 1、1\* 和 2 的 Actor 形状相同。首次训练阶段 3 时，请核对加载路径包含 `_steady_tray`，避免误用行走权重。

## 阶段 4　学生编码器蒸馏

[环境配置](source/steadytray/steadytray/tasks/envs/f3_steady_object_distill_env_cfg.py)使用 F3 的 `d435_link` 作为相机参考坐标系。教师输入为 32×114 维仿真特权历史，学生输入为 32×100 维本体和相机位姿历史，其中相机位姿为物体顶部位置 3 维加四元数 4 维。

[蒸馏配置](source/steadytray/steadytray/tasks/agents/f3_rsl_rl_ppo_cfg.py)使用 `AdaptedStudentTeacher` 和 FiLM。第三阶段 Actor、FiLM、动作头、Critic 和教师 Transformer 冻结，只训练学生 Transformer 编码器。

### 从阶段 3 开始训练

首次跨阶段加载时，`--checkpoint` 只填写文件名正则，`--load_run` 指向第三阶段目录。日志应显示 `Adapter Type: FILM`、`Student Encoder (TRAINABLE)` 和 `Teacher Encoder (FROZEN)`。

```bash
python scripts/rsl_rl/train.py --task F3-Steady-Object-Distillation \
  --resume --load_run '.*_object_teacher$' \
  --checkpoint 'model_3500\\.pt$' --run_name object_student \
  --num_envs 2048 --max_iterations 10000 --device cuda:0 --headless
```

小规模检查可改用 `--num_envs 64 --max_iterations 3 --run_name object_student_smoke`。

### 回放阶段 4

```bash
python scripts/rsl_rl/play.py --task F3-Steady-Object-Distillation \
  --load_run '.*_object_student$' --num_envs 4 --device cuda:0 --real-time
```

![img.png](img.png)
