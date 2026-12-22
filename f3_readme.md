# F3 训练与回放

阶段 1、可选阶段 1\* 和阶段 2 已注册。F3 从阶段 1 起就使用[带双腕支架的 URDF](source/steadytray/steadytray/assets/model/F3/F3_tray_holder.urdf)，阶段 2 再加入独立的空托盘。阶段 3、4 仍为命令模板。

**当前训练路线**　阶段 1 已完成。跳过阶段 1\*，完成下方终端准备后，直接用 `model_9999.pt` 进行阶段 2 空托盘微调。

| 阶段 | 任务 ID | 初始权重 | 场景 |
| --- | --- | --- | --- |
| 1 | `F3-Pre-Locomotion` | 从头训练 | 平地行走，额外抑制双臂动作与探索 |
| 1\* 可选 | `F3-Locomotion` | 阶段 1 | 平地全身行走，去掉双臂额外正则项 |
| 2 | `F3-Steady-Tray` | 阶段 1 或 1\* | 双腕支架和独立的空托盘 |
| 3 待接入 | `F3-Steady-Object` | 阶段 2 | 托盘上增加单个物体，训练教师编码器与适配器 |
| 4 待接入 | `F3-Steady-Object-Distillation` | 阶段 3 | 用相机坐标系下的物体观测蒸馏学生编码器 |

## 每次打开终端

在项目根目录运行以下命令。`--load_run` 依据当前工作目录查找日志。

```bash
conda activate steadytray
cd /home/dai/Projects/SteadyTray
export PYTHONPATH="$PWD:$PWD/scripts/rsl_rl${PYTHONPATH:+:$PYTHONPATH}"
```

查看本地已注册的 F3 任务和已有的训练记录。

```bash
python scripts/list_envs.py | grep 'F3-'
ls -1 logs/rsl_rl/f3_locomotion/
```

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

- 阶段 1、1\* 和 2 共用 `logs/rsl_rl/f3_locomotion/`。当前配置每 500 轮保存一次，正常结束时还会保存最后一轮。
- `--load_run` 接受运行目录名的正则表达式。若有多个实验，按时间戳选择最近的匹配目录。要复现实验，请指定完整目录名并加 `$`。
- `train.py` 的 `--checkpoint` 匹配所选运行目录中的文件名。`play.py` 的 `--checkpoint` 直接接文件路径。两者用法不同。
- 训练时请核对终端的 `Loading model checkpoint from`。这三个任务的网络形状相同，选错阶段也可能成功加载。

## 阶段 3–4 命令模板（尚未注册）

这两个任务需先在[任务注册文件](source/steadytray/steadytray/tasks/envs/__init__.py)中接入。以下模板假设后续 Runner 继续使用 `experiment_name = "f3_locomotion"`。

### 阶段 3　单物体教师策略

冻结持盘 Actor，训练教师编码器、适配器和 Critic。若选择动作残差，教师配置用 `ResidualActorCritic`，阶段 4 的 `adapter_type` 选 `residual`。若选择 FiLM，则对应 `AdaptedActorCritic` 和 `film`。

```bash
python scripts/rsl_rl/train.py --task F3-Steady-Object \
  --resume --load_run '.*_steady_tray$' --run_name object_teacher \
  --num_envs 2048 --max_iterations 10000 --device cuda:0 --headless
```

```bash
python scripts/rsl_rl/play.py --task F3-Steady-Object \
  --load_run '.*_object_teacher$' --num_envs 4 --device cuda:0 --real-time
```

### 阶段 4　学生编码器蒸馏

需先配置 F3 的相机参考坐标系。回放学生使用蒸馏任务，回放教师使用上面的阶段 3 任务。

```bash
python scripts/rsl_rl/train.py --task F3-Steady-Object-Distillation \
  --resume --load_run '.*_object_teacher$' --run_name object_student \
  --num_envs 2048 --max_iterations 10000 --device cuda:0 --headless
```

```bash
python scripts/rsl_rl/play.py --task F3-Steady-Object-Distillation \
  --load_run '.*_object_student$' --num_envs 4 --device cuda:0 --real-time
```

## 附录　查看 G1 支架与托盘

单独打开 [G1 机器人 USD](source/steadytray/steadytray/assets/usds/g1_side_tray_holder.usd) 可以查看双腕支架。独立托盘由[阶段 2 场景](source/steadytray/steadytray/tasks/envs/steady_tray_env_cfg.py#L21)创建。

**查看训练资产**　在 `steadytray` 环境中运行 `isaacsim`，通过 **File → Open** 打开下面的文件。选中 Stage 下的 `g1_29dof_rev_1_0`，鼠标移到视口，按 `F` 聚焦。要看细节，搜索 `tray_holder_link`，选中左侧或右侧节点后再按 `F`。静态观察无需启动物理仿真。

```text
/home/dai/Projects/SteadyTray/source/steadytray/steadytray/assets/usds/g1_side_tray_holder.usd
```

**查看安装结构**　打开 [G1 URDF](deploy/deploy_mujoco/g1_xml/g1_tray_holder.urdf)，查看[左腕支架](deploy/deploy_mujoco/g1_xml/g1_tray_holder.urdf#L813)、[右腕支架](deploy/deploy_mujoco/g1_xml/g1_tray_holder.urdf#L1040)和[相机挂点](deploy/deploy_mujoco/g1_xml/g1_tray_holder.urdf#L595)。

**查看完整场景**　在项目根目录打开 MuJoCo Viewer。第一条加载 URDF，关闭窗口后第二条加载包含 `plate` 和 `object` 的 MJCF。这是模型查看器，不会运行控制策略。

```bash
conda run --no-capture-output -n g1_deploy python -m mujoco.viewer \
  --mjcf=deploy/deploy_mujoco/g1_xml/g1_tray_holder.urdf
```

```bash
conda run --no-capture-output -n g1_deploy python -m mujoco.viewer \
  --mjcf=deploy/deploy_mujoco/g1_xml/g1_tray_holder.xml
```
