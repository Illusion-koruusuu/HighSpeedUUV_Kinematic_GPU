# HighSpeedUUV Kinematic

## 静态海床地形与定深巡航

本项目研究高速三维运动学 UUV 在静态海底山地环境中的避障与定深航行。目标是让学生在有限局部声呐观测下避开海床山体，尽量保持参考巡航深度，并在允许短时改变高度的条件下到达目标点。

项目不讨论推进器、空化、螺旋桨效率或高速水动力参数标定。训练和主评估使用三维 kinematic 模型，HoloOcean 已不再属于当前地形验证链路。

## 运行环境

锁定环境：

- Python 3.10；
- PyTorch 2.5.1 CUDA 12.4；
- Stable-Baselines3 2.7.0；
- NumPy 1.26.4、SciPy 1.13.1、Gymnasium 1.2.1。

首次部署：

```bash
./scripts/setup_env.sh
./scripts/test.sh
```

如系统 Python 缺少 `ensurepip`，可选择一个可正常创建 venv 的 Python 3.10：

```bash
PYTHON=/path/to/python3.10 ./scripts/setup_env.sh
```

## 任务定义

### 状态与动作

UUV 状态：

```text
(x, y, z, yaw, pitch, speed, yaw_rate, pitch_rate)
```

策略动作：

```text
[speed_command, yaw_rate_command, pitch_rate_command]
```

运动约束包括：

- 速度范围默认 1–50 节；
- 最大加速度和减速度；
- 最大偏航角速度与偏航角加速度；
- 最大横向加速度 `|u r|`；
- 最小转弯半径；
- 最大俯仰角和俯仰角速度。

### UUV 几何与控制周期

当前采用通用细长鱼雷型 UUV 的保守运动学外形：

```text
长度：2.00 m
直径：0.32 m
横截面半径：0.16 m
```

艇体沿航向和俯仰方向建模，地形碰撞与净距检查会考虑艇体长度、姿态和
0.16 m 横截面半径。声呐安装在艇体前端；目标成功判定仍使用艇体中心与
目标点的 5 m 球，不扩大任务捕获半径。

控制周期：

```text
dt = 0.1 s，控制频率 10 Hz
800 步/回合，最长 80 s
```

声呐每个控制步更新，历史每 4 步采样一帧，8 帧覆盖约 2.8 秒。

### 学生观测

```text
sonar_history : (8, 6, 12, 48)
target        : (4,)
motion        : (8,)
```

| 模块 | 内容 |
|---|---|
| `sonar_history` | 三路几何声呐的 8 帧历史，每 4 个控制步一帧，约覆盖 2.8 秒 |
| `target` | 目标俯仰、目标偏航、速度误差、归一化距离 |
| `motion` | 当前速度、巡航速度、速度上下限、偏航率、俯仰、俯仰率、深度误差 |

学生观测不包含 Dijkstra 路径、完整地形高度图、教师动作或未来轨迹。

## 静态海床地形

默认地形由以下部分叠加生成：

- 低频海床起伏；
- 18–30 个不同位置、尺度和方向的高斯山峰；
- 小尺度粗糙度。

固体区域定义为：

```text
z <= h(x, y)
```

场景默认参数：

| 参数 | 默认值 |
|---|---:|
| 起终点水平距离 | 650–900 m |
| 地形分辨率 | 20 m |
| 山体数量 | 18–30 |
| 最低/最高地形 | 约 0.4–62 m |
| 规划空间 | X ∈ [-100, 1100] m；Y ∈ [-750, 750] m；Z ∈ [0, 100] m |
| 参考巡航高度 | 30 m |
| 起点和目标点高度 | 相同 |
| 目标成功半径 | 5 m |
| 地形安全边界 | 8 m |
| 目标地形净距 | ≥ 12 m |

地形在整个回合内保持静态。声呐、运动线段碰撞、最小净距和教师 Dijkstra 都直接读取同一高度场。

场景预览：

```bash
./scripts/visualize_scenes.sh \
  --output output_model/terrain_preview \
  --num-scenes 6
```

## 定深巡航

起始高度同时作为本回合的参考巡航高度 `z_reference`。学生可为了躲避山体短时改变深度，但每步奖励包含：

```text
r_depth = -depth_hold_weight
          * min((|z - z_reference| / depth_hold_scale)^2, 1)
```

默认：

```text
depth_hold_weight = 0.2
depth_hold_scale  = 10 m
```

评估同时报告：

- 平均深度误差；
- 最大深度误差；
- 深度误差 RMS；
- 位于指定深度带内的步数比例。

checkpoint 选择顺序为：成功率、碰撞率、平均深度误差、最终深度误差、最终目标距离。这样可以避免仅因终点距离更短而选择定深恢复较差的模型。

## 教师与 BC–DAgger

### 教师

教师内部使用地形高度场构建 Dijkstra 代价场，并通过私有路径观测生成动作：

```text
[speed_action, yaw_rate_action, pitch_rate_action]
```

教师控制包括：

- 路径前视点方向和横向偏差控制；
- 终端阶段向真实目标点切换；
- 按速度和剩余距离提前减速；
- 近前方地形触发降速；
- 偏航率、俯仰率和俯仰率阻尼。

Dijkstra 只生成 BC/DAgger 动作标签，不进入学生观测。静态地形 PPO 使用
Dijkstra 代价势函数作为导航奖励，但不会把路径或完整代价场提供给策略。

### BC

BC 只保留教师成功回合的状态–动作对，使用加权动作均方误差：

```text
BC loss = mean(W_action × (a_student - a_teacher)^2)
```

默认采集 100,000 个成功训练 transition 和 15,000 个验证 transition。
默认动作权重为：

```text
速度 : 偏航 : 俯仰 = 1 : 2 : 4
```

可通过 `--bc-speed-weight`、`--bc-yaw-weight` 和
`--bc-pitch-weight` 调整。
目标距离小于 `--bc-near-goal-distance`（默认 100 m）的样本默认使用
`--bc-near-goal-weight=2.5` 倍监督权重，用于改善终端接近和避免目标前超时。

### DAgger

DAgger 在 BC 实际访问的状态上请求教师纠正：

```text
学生执行
  -> 记录学生状态
  -> 教师给动作
  -> 合并纠正数据
  -> 重新训练
```

默认：

```text
--dagger-rounds 10
--dagger-round-patience 2
--dagger-steps 30000
--dagger-workers 4
--dagger-gpu
--dagger-envs 4
--dagger-epochs 5
--dagger-eval-interval 2
--dagger-max-data-steps 60000
```

BC 和 DAgger 使用静态海床地形；闭环成功率达到门槛后才进入 PPO。
连续 2 轮没有产生更好的静态模型时停止 DAgger；设置
`--dagger-round-patience 0` 可强制跑完所有轮次。
每轮开始前恢复到当前最佳 checkpoint；累计纠正数据默认最多保留最近
60,000 步，避免旧纠正数据无限累积。

在 CUDA 训练时，DAgger 会让多个 CPU 环境负责推进地形和教师路径，主进程
把这些环境的观测合并后一次送入 GPU 策略推理。`--dagger-gpu` 默认开启，
`--dagger-envs` 控制并行环境数量。BC 的观测缓存也会在显存足够时复用，
减少每个 epoch 重复的 CPU 到 GPU 拷贝。使用 `--no-dagger-gpu` 可回退到
原来的多进程 CPU 推理。

## 残差 PPO

最终动作：

```text
a_final = a_BC + 0.30 × a_residual
```

残差动作头零初始化。PPO 开始前严格冻结：

- 声呐/状态特征提取器；
- Actor 策略 MLP `policy_net`；
- 基础动作头 `action_net`；
- 残差头和探索方差。

Critic warmup 默认 30,000 步，期间只更新价值网络；warmup 后开放残差动作头和 `log_std`。该机制已经加入梯度状态测试，避免旧版“名义冻结、实际仍更新 Actor MLP”的问题。

PPO 默认使用 Dijkstra 代价势函数：

```text
Phi_d(s) = -dijkstra_cost_to_goal(s) / 100
r_dijkstra = gamma × Phi_d(s_next) - Phi_d(s)
```

`--reward-mode euclidean` 可保留欧氏距离对照。Dijkstra 奖励环境只构建
代价场，不构建教师路径；因此 PPO 不会访问路径观测。

PPO 每步奖励：

```text
r = r_distance
    - 0.3 × speed_error
    - 0.2 × terrain_safety_penalty
    - depth_hold_penalty
    - 0.02
    + terminal_reward
```

终端奖励：

- 到达目标：`+100`；
- 碰撞：`-200`；
- 越界：`-200`；
- 超时：额外 `-50`。

## 训练

默认完整训练：

```bash
./scripts/train.sh \
  --device cuda \
  --sensor-backend gpu \
  --sensor-device cuda \
  --output output_model/seabed_depth_ppo \
  --overwrite
```

仅训练 BC/DAgger：

```bash
./scripts/train.sh \
  --bc-only \
  --num-envs 1 \
  --n-steps 8 \
  --batch-size 8 \
  --device cuda \
  --sensor-backend gpu \
  --sensor-device cuda \
  --output output_model/seabed_bc \
  --overwrite
```

从 BC checkpoint 启动 PPO：

```bash
./scripts/train.sh \
  --resume-model output_model/seabed_bc/bc_model.zip \
  --device cuda \
  --sensor-backend gpu \
  --sensor-device cuda \
  --output output_model/seabed_depth_ppo \
  --overwrite
```

`--resume-model` 会保留 BC 策略参数，但使用当前 PPO 命令重新配置
`n_steps / batch_size / n_epochs / gamma / GAE / entropy / target_kl`，
因此 BC-only 阶段的小型 rollout 配置不会带入正式 PPO。

PPO 默认启用 `--batched-gpu-env`：将运动学、艇体碰撞、三路声呐、
声呐历史和奖励合并为一个 GPU batch。静态地形的 Dijkstra 代价场在
每次 reset 时由 CPU 构建并上传，之后在 GPU 上插值。旧多进程环境可用
`--no-batched-gpu-env`。

PPO 默认从 50k 步开始检查成功率早停：

```text
--ppo-early-stop-start-step 50000
--ppo-early-stop-patience 3
```

连续 3 次开发集评估都没有更高成功率时停止；设置为 0 可关闭。

训练输出：

```text
bc_initial_model.zip
dagger_round_*_student.zip
dagger_round_*_model.zip
bc_model.zip
ppo_kinematic.zip
ppo_kinematic_final.zip
best_eval.json
run.json
csv/progress.csv
csv/monitors/
```

## 评估

```bash
./scripts/evaluate.sh output_model/seabed_depth_ppo/ppo_kinematic.zip \
  --episodes-per-speed 100 \
  --episode-steps 800 \
  --seed 1000 \
  --speeds-knots 50 \
  --depth-tolerance 5 \
  --device cuda \
  --output output_model/seabed_depth_eval
```

主要指标：

- 成功率；
- 碰撞率、越界率、超时率；
- 平均速度；
- 平均/最大深度误差和深度 RMS；
- 到达时的最终深度误差；
- 5 m 深度带内时间比例；
- 最小海床净距；
- 最大横向加速度和俯仰；
- 路径长度。

输出：

```text
csv/evaluation_metrics.csv
csv/evaluation_summary.csv
evaluation_summary.json
evaluation.png
trajectories/*.npz
```

## 轨迹可视化

```bash
./scripts/visualize.sh output_model/seabed_depth_eval \
  --output output_model/seabed_depth_visualization \
  --max-trajectories 10
```

诊断图包含：

- 三维海床和 UUV 轨迹；
- 速度跟踪；
- 俯仰、偏航和偏航角速度；
- 目标距离和海床净距。

实时播放或导出视频：

```bash
./scripts/play.sh \
  output_model/seabed_depth_eval/trajectories/speed50_seed1000.npz \
  --save output_model/seabed_depth_eval/playback.mp4
```

## 运动学基准

```bash
./scripts/benchmark.sh
```

该基准使用自由空间检查加速度、转弯半径、横向加速度和制动距离，不修改训练地形。

## 测试

```bash
./scripts/test.sh
```

当前测试覆盖：

- 地形生成、静态度和重建一致性；
- 地形声呐、运动线段碰撞和 CPU/GPU 一致性；
- Dijkstra 地形边界与可达性；
- 深度误差观测和定深奖励；
- 学生观测无路径；
- BC/DAgger 数据格式；
- 残差 PPO 策略路径冻结；
- checkpoint 深度指标排序；
- 轨迹诊断图。
