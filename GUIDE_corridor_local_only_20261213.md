# 指导文件：走廊场景局部信息 PPO 改进计划（方向 B）

**前提**：学生只用局部观测（声呐 + 目标 + 运动 + sonar_gap），**不**给全局路径、不给先验航路点，不走“global planner + local RL”的方向 A。

**论文目标**：BC+DAgger 约 60–70% → PPO 提升到 ≥90%。  
**用户偏好**：改代码默认值，不堆 CLI 标志；训练用 `nohup`，日志写 `nohup_out/`。

---

## 一、先修代码基础设施（P0，必须）

当前 scratch PPO 的 0% / 100% 碰撞，有一半以上是 bug 和配置造成，不能直接下结论。

### 1.1 GPU 批量环境补上走廊（必须）

`kinematic_uuv/gpu_batch_env.py` 的 `_sample_episode_terrain()` 调用 `SeabedTerrain.sample()` 时**没传 `corridor`**，`_copy_template()` 也没复制走廊参数。结果：GPU 训练在普通山体地形上跑，评估却在带走廊的 CPU 环境上测，训练评估不是同一个任务。

**改动位置**
- `kinematic_uuv/gpu_batch_env.py:556` `_sample_episode_terrain()`：在 `SeabedTerrain.sample(...)` 调用里补上：
  - `corridor=((0.0, 0.0), goal_xy)`（起点固定原点，目标即走廊终点）
  - `corridor_ridge_count`、`corridor_ridge_height`、`corridor_gap_width`、`corridor_wall_height`、`corridor_half_width`（从模板属性读）
- `kinematic_uuv/gpu_batch_env.py:255` `_copy_template()`：把 `terrain_corridor_*` 五个走廊参数加进 `attributes` 元组，让 GPU 环境继承走廊配置。
- 统一采样顺序：CPU 环境（`env.py:389`）是先定目标再生成走廊；GPU 端也要保持一致，**先落在原点 60 m 平台内，再沿连线挖走廊**，避免两边地形分布不同。

**验收**
- 同一 `seed` 下，CPU 环境和 GPU 环境生成的 `terrain.height_grid` 完全相同。
- GPU 环境 `reset()` 后 `terrain_corridor == True` 且走廊沿起点—目标连线。

### 1.2 奖励封顶与终止修复（必须）

当前速度惩罚不封顶，70 节巡航下每步罚约 0.39，1500 步累计约 -600；撞山只罚 -200，超时罚 -150。策略学会“尽快撞山结束回合”，这正是 `progress.csv` 里“回合越短回报越低、碰撞率被出界率抵消”的原因。

**改动位置**
- `kinematic_uuv/env.py:1010–1018` 和 `kinematic_uuv/gpu_batch_env.py:1096–1103`：
  - `speed_penalty` 每步封顶在 `0.02`（如 `min(speed_penalty, 0.02)`）。
  - `safety_penalty` 每步封顶在 `0.02`。
  - `depth_hold_penalty` 每步封顶在 `0.02`。
  - 保留 `collision_penalty=200`、`timeout_penalty=150`，并保证：**成功回报（+100）+ 进度奖励 > 0，且碰撞/超时的总损失严格大于一直飞行不撞不超时的总损失**。
- `kinematic_uuv/env.py:1046` 和 `kinematic_uuv/gpu_batch_env.py:1113`：`terminated = collided or reached or out_of_bounds`，超时不终止（`terminal_timeout` 保持 False），避免 PPO 把“活到截止”当成坏结局。

**验收（写一个快速单元测试）**
用固定种子跑 10 回合，分别执行三种行为，断言回报排序：
1. 教师策略（可复现动作）→ 最高
2. 朝目标匀速直飞、不撞不超时 → 中间
3. 立刻原地撞山 → 最低

如果排序不成立，继续调速度/安全/深度惩罚的数量级，直到成立。

### 1.3 DAgger 教师标签每步重新规划（必须）

`env.py:622` 的 `_cached_path` 只在 `reset()` 时算一次，之后不再更新。学生偏离路线后，教师给的标签是“拉回原路线”，那条线可能穿过山体，标签本身就有碰撞。

**改动位置**
- `kinematic_uuv/env.py:622–625` `_current_path()`：每次调用都从**当前位置**重新调用 `_plan_path()`，不再缓存旧路径（或缓存但每 `step()` 失效一次）。
- 代价场 `build_cost_field` 已是全图到目标，从当前点沿梯度回溯很便宜，不影响速度。

**验收**
- DAgger 收集的教师轨迹中，沿教师动作执行的轨迹不再出现“标签指向山体内部”的情况。

### 1.4 sonar_gap 特征去重（必须）

`env.py:674–681` 和 `gpu_batch_env.py:756–805` 里，gap 的第 5 维 `center_offset` 和第 1 维 `bearing` 完全重复，浪费一维输入。

**改动位置**
- `kinematic_uuv/env.py:674–681` `_sonar_gap()`：把第 5 维 `bearing` 替换为“有用的新特征”（比如缺口中心的最近障碍距离，或前向最小距离与缺口宽度的比值），保持 6 维但语义不重复。
- `kinematic_uuv/gpu_batch_env.py:756–805` `_sonar_gap_tensor()`：同步改，保持 CPU/GPU 一致。
- `kinematic_uuv/policy.py:42` `state_keys` 不变（仍读 6 维）。

---

## 二、把任务调到“局部可解”（方向 B 核心）

方向 B 的关键是：学生只有 300 m 声呐和局部 gap，走廊里不能出现“必须看到全图才能选对缺口”的陷阱。

### 2.1 走廊参数调整：保证每个缺口在声呐范围内可见，无死路

`kinematic_uuv/terrain.py:119–142` 生成 4 道横向山脊，缺口位置随机；`terrain.py:143–155` 起点平台只削 60 m 圆圈，其余地图不削。

**改动位置**
- `kinematic_uuv/terrain.py:120–126`：`ridge_center = fraction * corridor_length` 改为**等间距**布置（`index / corridor_count`），去掉 `(index + 0.65) / count` 的偏移，让缺口位置可预期。
- `kinematic_uuv/terrain.py:124–126`：`gap_center` 限制在 `±0.25 * corridor_half_width`（即 ±65 m）内，不要贴近边缘，避免缺口贴着峡谷壁。
- `kinematic_uuv/terrain.py:113` `active` 掩码：走廊外不再叠加 `corridor_height`，或者把 `corridor_half_width + 220` 缩到 `corridor_half_width`，消除走廊外的“绕行陷阱”，让学生必须从缺口通过。
- `kinematic_uuv/terrain.py:146–155`：把 `start_cap` 半径从 60 m 扩到 **120–150 m**，并把 `start_cap` 公式里的 `0.06 * max(start_distance - 25, 0)` 改小，确保起点附近平坦，避免起手就撞山。
- 走廊内**不再生成随机背景山峰**：在 `active` 掩码内把随机 `mountains` 置零，只保留设计好的 4 道山脊 + 峡谷壁。否则学生靠局部观测分不清哪个峰是“可绕过的背景”，哪个是“走廊墙”。

**验收**
- 教师（Dijkstra + 干净观测）在同一组种子 7000–7009 上成功率从 8/10 提升到 **≥9/10**。
- 学生 BC 在走廊场景上不再出现“明明缺口就在前面却转弯撞墙”的系统性失败。

### 2.2 课程学习：先无走廊/低山，再逐步加回

当前默认直接上满难度（60–90 座峰，最大 280 m，4 道走廊山脊），BC 从零开始学不出来。

**改动位置**
- `training/train.py`：`--curriculum-steps` 默认从 `0` 改为 `300000`（或让用户在 defaults 里打开）。
- `training/train.py:2085` `CurriculumCallback` 的 `curriculum_start` / `curriculum_end`：峰数从 `(18, 30)` 到 `(60, 90)`，最大高度从 `62` 到 `280`，电流/噪声/脱校从 0 到满值，线性退火。
- 走廊参数也随课程退化：`curriculum_start` 里 `corridor_ridge_height=0`（无走廊障碍），`curriculum_end` 里恢复到 150 m。

**验收**
- 第 1 阶段（无走廊、低峰）BC 成功率能迅速到 50% 以上，证明基本避障能学。
- 课程推进到满难度后，成功率不回落（或回落后能通过 PPO 找回）。

### 2.3 观测历史调整（P2）

交接文档建议：`--sonar-history-length 8 --sonar-history-stride 2`。当前默认 `3 / 4`，覆盖约 0.8 s，70 节下约 29 m，不到一艘艇长（34.69 m）。

**改动位置**
- `training/train.py:1094–1095`：`--sonar-history-length` 默认 `8`，`--sonar-history-stride` 默认 `2`。
- 同步改 `kinematic_uuv/env.py` 默认（如果有）和 `gpu_batch_env.py` 的对应属性复制。

---

## 三、BC + DAgger 阶段（目标：≥60–70%）

当前 BC 只有 1%，数据量也太少（105 个训练回合，16 个验证回合）。

### 3.1 扩大数据量

**改动位置**
- `training/train.py`：`--bc-steps` 默认从 `100000` 提到 **1000000**（约 1000 个以上场景）；`--dagger-rounds` 保留 6，`--dagger-steps` 保留 30000。
- 或者保持 `bc-steps=100000` 但开 `--dagger-rounds` 到 10，让 DAgger 多收几轮学生自游数据。

### 3.2 教师上限先抬上去

2026-12-13 的教师只有 8/10。要 BC 偼到 60–70%，教师本身不能经常撞。

**改动位置**
- 在做完 2.1（走廊局部可解）后，重新跑教师 10 种子，确认 ≥9/10。
- `kinematic_uuv/teacher.py` 里 `near_front` 阈值 `50.0 / sonar_range` 和 `side_hits` 阈值 `25.0 / sonar_range`：在走廊窄缝（100 m）里稍微放宽，避免教师在缺口边缘过度减速导致超时。

### 3.3 BC 参数放宽

当前 `--bc-min-success-rate 0.60`，BC 阶段就失败了，DAgger 没继续跑。

**改动位置**
- `training/train.py:1292`：`--bc-min-success-rate` 默认放到 **0.40**（或关掉早停，只看验证集动作 MSE < 0.05）。
- `--bc-patience` 从 2 改到 5，给 BC 更多收敛时间。

### 3.4 验收标准
- BC 最终评估成功率 **≥60%**（走廊场景，100 回合）。
- DAgger 每轮学生成功率不回退，第 6 轮后 **≥70%**。
- 如果 BC 卡在 40–50%，不要强行 PPO，回到 2.1 再简化走廊。

---

## 四、PPO 阶段（目标：≥90%）

### 4.1 从 BC 初始化，不要 scratch

当前 scratch PPO `lr=1e-5`、`log_std=-2.5`，`train/std` 全程 0.082 不动，几乎不探索，结论无效。

**改动位置**
- `training/train.py` 默认：`--learning-rate 3e-4`（或 `--resume-model` 指向 BC/DAgger 最佳 checkpoint），`--log-std-init -1.0`（初始探索足够大），`--ent-coef 0.01`。
- `--critic-warmup-steps` 保留 50000，让 critic 先学价值函数，再放开 actor。

### 4.2 PPO 超参（改 defaults，不用 CLI）

- `--n-steps`：每 worker 8192 步总量（保持）。
- `--gamma 0.999`、`--gae-lambda 0.995` 保持。
- `--clip-range` 默认 0.2，`--n-epochs` 10。
- 如果 PPO 从 BC 初始化后成功率不升，先加 `--bc-anchor-weight 0.3`（冻结 BC 动作锚点，线性衰减到 0.02），防止 PPO 一开始就把好策略扰坏。

### 4.3 验收标准
- 训练评估（200 回合，seed 500000）：成功率 **≥90%**，碰撞率 <10%，超时率 <10%。
- 如果 PPO 卡在 60–70% 且不再上升，说明任务对局部信息仍然不够，回到 2.1 进一步简化走廊（减少山脉数、加宽缺口）。

---

## 五、运行命令（nohup，按用户偏好）

### 训练：BC gap（含 DAgger）

```bash
cd /home/action/code_lyx/HighSpeedUUV_Kinematic_GPU
CUDA_VISIBLE_DEVICES=0 nohup python -u -m training.train \
  --output output_model/seabed_largeauv_bc_local_v1 \
  --device cuda --sensor-backend gpu --sensor-device cuda --overwrite \
  --bc-only \
  --episode-steps 1500 --goal-radius 15 \
  --bc-steps 1000000 --dagger-rounds 6 --dagger-steps 30000 \
  --bc-epochs 20 --bc-learning-rate 3e-4 --bc-eval-episodes 100 \
  --bc-min-success-rate 0.40 --bc-patience 5 \
  --sonar-history-length 8 --sonar-history-stride 2 \
  --curriculum-steps 300000 \
  --eval-seed 500000 --allow-low-bc \
  > nohup_out/seabed_largeauv_bc_local_v1.log 2>&1 &
```

### 训练：PPO 从 BC 初始化

BC 跑完后，从 `output_model/seabed_largeauv_bc_local_v1/bc_model.zip`（或 dagger 最佳模型）继续：

```bash
cd /home/action/code_lyx/HighSpeedUUV_Kinematic_GPU
CUDA_VISIBLE_DEVICES=1 nohup python -u -m training.train \
  --output output_model/seabed_largeauv_ppo_local_v1 \
  --device cuda --sensor-backend gpu --sensor-device cuda --overwrite \
  --resume-model output_model/seabed_largeauv_bc_local_v1/bc_model.zip \
  --resume-log-std -1.0 \
  --episode-steps 1500 --goal-radius 15 --timesteps 1000000 \
  --learning-rate 3e-4 --log-std-init -1.0 --ent-coef 0.01 \
  --critic-warmup-steps 50000 --bc-anchor-weight 0.3 \
  --sonar-history-length 8 --sonar-history-stride 2 \
  --eval-seed 500000 --eval-episodes 200 \
  > nohup_out/seabed_largeauv_ppo_local_v1.log 2>&1 &
```

### 查看进度
```bash
tail -f nohup_out/seabed_largeauv_bc_local_v1.log
tail -f nohup_out/seabed_largeauv_ppo_local_v1.log
```

---

## 六、如果失败的回退顺序

1. **BC 卡在 <50%**：先不碰 PPO，回到 2.1 再简化走廊（减少山脉、加宽缺口、去背景山峰），同时扩大 BC 数据量。
2. **BC 到 60–70% 但 PPO 不上升**：检查 1.2 奖励封顶是否生效；把 `--bc-anchor-weight` 调大或延长衰减；检查 `log_std` 是否太小导致不探索。
3. **PPO 上不了 90% 且教师也只有 80%**：任务对局部信息仍然太难，必须在方向 B 内继续简化（例如把 4 道山脊减到 2 道，或把缩放到 2 道），再重训。

---

**下一步建议**：先做 1.1（GPU 补走廊）+ 1.2（奖励封顶）+ 2.1（走廊局部可解），跑通教师 ≥9/10，再启动 BC。不要在现有 `scratch` checkpoint 上继续加步数，那组数据已经失效。
