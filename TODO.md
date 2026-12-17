# HighSpeedUUV TODO

> 更新时间：2026-12-01　分支：`test`
> 详细背景见 `交接文档_PPO调试_20261201.md`。

## 一、目标与当前状态

论文导向（不上实机）：静态海床高度场中，UUV 用局部声呐避障、定深/变深航行并到达目标球。
叙事为 **BC/DAgger 60–70% → PPO ≥90%**。

| 版本 | 任务 | BC | PPO | 净增益 | 速度 | 结论 |
|---|---|---:|---:|---:|---:|---|
| v19 | 50 节、12 m、干净环境 | 76.3% | 90.0% | +22 | 28.1 kn | 有效 |
| v24 | 70 节、12 m、干净环境 | 86.9% | 91.9% | +8 | 39.3 kn | 有效 |
| v25 | 70 节、8 m、海流 + 声呐噪声 | 73.1% | **83.75%** | +17 | 48.2 kn | **论文主结果** |
| v29 | 极端地形 + 随机目标深度 + 全扰动 | 68.1% | **71.25%** | +5 | 38.0 kn | 鲁棒性消融，待提升 |

- 教师上限：标准地形 100%，极端地形 97.5%（这个数要在论文里写清楚，作为上界）。
- v29 的主要短板：**碰撞 25.6%**、开发集 85% vs 独立 71%（选模过拟合）。
- 只信独立 160 地形配对评估，不信开发集峰值。

## 二、必须保持的约束

- 地形在回合内静态；起点、终点 3D 位置对策略不可见。
- 学生观测只有 `sonar_history / target / motion`，不含完整高度场、Dijkstra 路径、教师动作。
- PPO 只用 Dijkstra 代价势函数作奖励，不构建教师路径。
- 地形真实碰撞边界与教师规划安全边界分开记录。
- BC、DAgger、PPO、评估使用同一地形分布与观测接口。

## 三、待修漏洞（按严重度）

| # | 严重度 | 位置 | 问题 | 影响 | 状态 |
|---|---|---|---|---|---|
| 1 | 高 | `training/train.py:1473` | `VecNormalize` 每次新建，从不加载 | 续训时 critic 失效；训练初期 `+100/−200/−150` 被 `clip_reward=10` 裁成 `±10`，与每步 shaping 的比例失真 | 未修 |
| 2 | 高 | `kinematic_uuv/env.py:626-629` | 导航噪声加在目标距离上，`0.005×distance/1000` = **5 m 标准差** | 捕获半径仅 8 m，agent 无法判断何时刹车，是 v29 终端超时的主因之一 | 未修 |
| 3 | 高 | `training/train.py:825-848` | 早停计数只看成功率 | 碰撞率/定深仍在改善也不清零。v13 因此在碰撞率 6.5%→2.5% 时被停掉 | 未修 |
| 4 | 中 | `train.py:1118` vs `:1159` | BC 选模 40 回合 CPU，PPO 选模 200 回合 GPU | 两者不能直接比较（曾出现 40 回合 95%、200 回合 86.5%） | 未修 |
| 5 | 中 | `gpu_batch_env.py:442,771,786,825,1007` | 环境噪声用全局 `torch.randn_like` / `torch.rand` | 与策略采样共用随机流，消融不可复现 | 未修 |
| 6 | 中 | `kinematic_uuv/env.py` 定深项 | 极端地形下 `depth_hold_weight=0.2` 与避碰冲突 | 爬升 20 m 绕峰，整回合罚分最高 160，与成功 +100 同量级，策略倾向贴原深度撞山 | 未修 |
| 7 | 低 | `kinematic_uuv/env.py:715` | `_desired_speed` 已是死代码 | `speed_error` 改用 `cruise_speed` 后无人调用，易误导 | 未修 |
| 8 | 低 | `env.py:407-419`、`gpu_batch_env.py:590-596` | 目标采样 200 次失败时回退到 `start_z` | 静默忽略 `goal_depth_offset`，个别回合任务难度突变 | 未修 |

## 四、执行计划

### P0　先把度量做对（不训练，1 天内）

- [ ] 选模改用独立验证集（如种子 500000–500199），4000–4159 永久保留为测试集
- [ ] BC 与 PPO 统一用 GPU 批量 200 回合评估（修漏洞 #4）
- [ ] 早停判据改为 `_selection_key` 改善（成功率/碰撞/定深任一改善即清零，修漏洞 #3）
- [ ] 训练开始时加载 `vecnormalize.pkl`，运行时保存（修漏洞 #1）
- [ ] `nav_noise` 距离项 `0.005` → `0.001`（5 m → 1 m，修漏洞 #2）
- [ ] v29 环境定深权重 `0.2` → `0.05`（修漏洞 #6）
- [ ] GPU 环境噪声改用独立的 `torch.Generator`（修漏洞 #5）
- [ ] 删除 `_desired_speed` 死代码（漏洞 #7）

### P1　用机制打碰撞（v29 碰撞 25.6%）

按预期收益排序，三条独立验证：

1. [ ] **失败回合 DAgger 重放**（最推荐）：收集 PPO 在 v29 环境撞山的回合，取撞击前 50–100 m 的状态让教师打标签，高权重混入 BC 数据重训。目标 BC 68% → 75%。
2. [ ] **难度课程**：前 300k 步从「18–30 峰 / 62 m / 海流 0 / 噪声 0」线性退火到 v29 完整配置。
3. [ ] **安全裕度退火**：训练期碰撞判定加 1 m 裕度，随训练线性退到 0。

> 注：单纯调碰撞惩罚/裕度已被证明只是在「碰撞 ↔ 超时」之间转移（v18/v26），不要再做。

### P2　非对称 actor-critic（特权 critic）

噪声环境下收益最大的架构改动。当前 actor 与 critic 看同一份带噪观测，值函数被噪声主导，advantage 不准。

- [ ] 观测 dict 增加 `privileged` 字段：真实目标向量、真实海床净距、真实海流、Dijkstra 势
- [ ] 策略 actor 分支只取 `sonar_history / target / motion`，critic 分支取全部
- [ ] 验证：critic 的 explained_variance 应显著高于现状；评估时 critic 不参与，不影响部署口径
- 论文表述：部署仅用机载传感器，特权信息只用于训练 critic

### P3　终端捕获

- [ ] 距离噪声修好后复核 8 m 半径是否够；若仍不足放到 10 m，注明「与噪声水平匹配」
- [ ] 50 m 内距离势从 `−d/50` 加陡到 `−d/20`
- [ ] 50 m 内加入终端 BC 损失（复用 `bc_near_goal_weight` 思路）

### P4　容量判断与训练预算

- [ ] **先做诊断**：比较 BC 在教师数据上的 train/val 动作 MSE
  - MSE 高 → 容量问题：`features_dim` 256→384，或 LSTM 128→192
  - MSE 低但闭环只有 68% → 分布偏移：继续 DAgger，而不是加网络
- [ ] 64 环境、2–3M 步、每 50k 评估
- [ ] 保持 v13 验证过的保守参数（actor 1e-5 / critic 3e-4 / `target_kl` 0.01–0.02）
  - v13 激进参数（3e-5、KL 0.03、锚定 0.05）在 125k 步崩到 43%，禁止再用
- [ ] BC 锚定保持 0.3 → 0.02 衰减，可改为 KL 到参考策略

## 五、论文口径

- **主结果**：v25（83.75%，BC 73.1%，+10.6 pp，48 节）
- **鲁棒性**：v29（极端地形 + 全扰动）。若经 P1+P2 提到 80% 以上，升级为第二主结果
- 需要更新：`技术报告_环境重构与PPO调优_20261129.md` 里的 v25 数字仍是修复前的 88.1%，必须改为 83.75%

## 六、运行与验收

```bash
# 唯一可信口径
python -m training.evaluate \
  output_model/seabed_ppo_vXX/best_model.zip \
  --baseline-model output_model/seabed_bc_.../bc_model.zip \
  --episodes-per-speed 160 --seed 4000 --speeds-knots 70 \
  --device cuda --output output_model/seabed_ppo_vXX/paired_eval_160
```

训练启动（用户偏好：改默认值，不堆命令行参数）：

```bash
cd /home/action/code_lyx/HighSpeedUUV_Kinematic_GPU && \
nohup python -m training.train \
  --resume-model <bc_checkpoint> \
  --output output_model/<run_name> \
  --device cuda --sensor-backend gpu --sensor-device cuda --overwrite \
  > nohup_out/<run_name>.log 2>&1 &
```

训练期检查点：

- 前两轮 `approx_kl` < 0.02，且不触发 KL 早停
- warmup 期间 actor 参数不变
- 放开 actor 前 `explained_variance` > 0.5
- rollout 成功率不低于评估 15 个百分点以上

## 七、关键代码

- 地形生成：`kinematic_uuv/terrain.py`
- 环境、奖励、扰动：`kinematic_uuv/env.py`
- 批量 GPU 环境：`kinematic_uuv/gpu_batch_env.py`
- 地形声呐：`kinematic_uuv/sensors.py`
- 教师代价场与动作：`kinematic_uuv/dijkstra.py`、`kinematic_uuv/teacher.py`
- 策略（CNN + LSTM + 残差）：`kinematic_uuv/policy.py`
- PPO、BC 锚定：`kinematic_uuv/ppo.py`
- checkpoint 加载（拆分组优化器）：`kinematic_uuv/checkpoint.py`
- 训练流程：`training/train.py`；BC 数据：`training/teacher_data.py`；DAgger：`training/dagger.py`
- 独立评估：`training/evaluate.py`；教师上限：`training/teacher_ceiling.py`

## 八、容易踩的坑

- 不要用旧的 `paired_eval_160/`（v25 那批是干净环境结果），只看含新扰动参数的评估目录。
- 不要在 200 个固定开发地形上反复选最好——任务越难过拟合越严重（v29 开发集 85% vs 独立 71%）。
- 不要把低空贴地飞行当作定深巡航成功。
- 不要把 Dijkstra 路径、完整代价场或高度场泄露给学生。
- 不要混用不同观测维数的旧 checkpoint。
- 不要只增加训练步数，先固定同一种子下的 BC 基线做配对。
- v13 起 optimizer 拆成 actor/critic 两组，必须用 `kinematic_uuv.checkpoint.load_ppo` 加载，标准 `PPO.load` 会报 parameter groups 错误。

## 九、待办：低维声呐 + MLP（静态障碍）

- 参考低维声呐方案：前向声呐 12×48 → min-pool 8×8（64 维）；距离 min-pool，hit mask max-pool；距离按 `sonar_range_max` 归一化。
- 标量保留 target 4 + motion 8 + sonar_gap 6 = 18 维；actor 输入约 82 维（接近论文的 78 维）。
- 静态海床下可先去掉 LSTM；如果噪声/丢帧明显，再保留 2 帧 stack。
- 8×8 覆盖 300 m 太粗，建议先做 8×8 @ 120–150 m，或 12×12 @ 300 m。
- 先做 A/B：低维 MLP vs 当前 27,666 维 CNN+LSTM，比较 BC 成功率、训练速度和缺口通过率。
