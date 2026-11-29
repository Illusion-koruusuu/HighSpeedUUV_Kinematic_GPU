# HighSpeedUUV 项目交接与 TODO

> 更新时间：2026-11-26
> 分支：`test`

## 一、唯一有效任务

UUV 在静态海底山地高度场中：

1. 使用局部声呐避障；
2. 尽量保持参考巡航深度；
3. 允许为避障短时改变深度；
4. 在 50 节目标速度下到达终点；
5. 不碰撞、不越界，并尽量保持速度。

当前 UUV：通用鱼雷型，长 2.0 m、直径 0.32 m；控制周期 0.1 s。

当前研究路线：

```text
静态海床地形
  -> Dijkstra 教师
  -> 静态 BC
  -> 静态 DAgger
  -> 静态 BC 成功率门槛
  -> 静态地形残差 PPO
  -> 成功率 + 定深 + 安全多指标评估
```

## 二、必须保持的约束

- 地形在整个回合内静态；
- Dijkstra 路径不进入学生观测；PPO 只使用代价势函数作为奖励；
- 学生观测只有 `sonar_history / target / motion`；
- 学生观测不得包含完整高度场或路径；
- BC、DAgger、PPO 和评估使用同一地形分布与学生观测接口；
- 起点和终点保持同一参考高度；
- PPO 使用静态地形 Dijkstra 代价势函数，不构建或使用教师路径；
- 地形真实碰撞边界与教师规划安全边界分开记录。

## 三、当前代码状态

已完成：

- [x] 删除球形障碍场景和动态障碍机制；
- [x] 删除旧 `path` 学生观测，并加入无路径泄露的 Dijkstra 奖励；
- [x] 删除动态障碍重规划、速度课程和 HoloOcean 球形回放入口；
- [x] 海床地形成为环境和教师唯一场景；
- [x] 声呐、碰撞、净距、Dijkstra 全部读取高度场；
- [x] 学生 `motion` 固定包含归一化深度误差；
- [x] PPO 奖励固定包含定深惩罚；
- [x] 残差 PPO 严格冻结 Actor 策略 MLP 和基础动作头；
- [x] checkpoint 排序纳入碰撞率和平均深度误差；
- [x] 评估报告平均/最大深度误差、RMS 和深度带比例；
- [x] 支持从 seabed-v4 BC checkpoint 继续 PPO；
- [x] 清理球形/动态障碍单元测试；
- [x] GPU 声呐测试仅保留地形版本。
- [x] PPO 训练支持批量 GPU 环境；
- [x] PPO 支持成功率无提升早停；

## 四、当前默认配置

### 地形

```text
地形分辨率：20 m
山峰数量：18–30
地形高度：约 0.4–62 m
巡航高度：30 m
教师安全边界：8 m
目标地形净距：≥ 12 m
```

### 观测

```text
sonar_history: 8 × 6 × 12 × 48
target: 4
motion: 8
```

### BC/DAgger

```text
BC 训练数据：100,000 transition
BC 验证数据：15,000 transition
DAgger 轮数：最多 10，连续 2 轮无改进停止
每轮数据：30,000 transition
最近纠正数据上限：60,000 transition
BC 门槛：60%
BC 动作权重：速度 / 偏航 / 俯仰 = 1 / 2 / 4
终端样本：目标距离 <100 m 时权重 ×2.5
```

### PPO

```text
最大步数：300,000
残差幅度：0.30
Critic warmup：30,000
Dijkstra 势函数尺度：100 m
定深权重：0.2
定深深度量程：10 m
```

v3 和本轮 v4 的实跑设置为 100,000 步预算、20,000 步 Critic 预热、残差尺度 0.30、BC 动作锚定权重 0.075。

## 五、下一步实验

### P0　用 PPO v4 验证 Dijkstra 插值修复

- [x] 固定 `seabed_bc_v4/bc_model.zip`。该策略在开发种子 0–39 上成功 29/40，通过 60% 的 BC 门槛。
- [x] 在 A100 上完成 v2、v3 最终权重与 BC 的逐种子配对。测试种子 1000–1039 上，BC 成功 25/40，v2 成功 16/40，v3 成功 26/40。详见[配对记录](output_model/ppo_v2_v3_audit_20261125/paired_results.csv)。
- [x] 批量代价插值已覆盖无有效邻点、合法零代价、部分邻点可用、上边界和越界。用原地形复核离海床 2 m 和 7 m 的位置，CUDA 与单环境代价均为 1686.15。
- [x] 已在 A100 启动 `seabed_ppo_v4`，训练参数与 v3 对齐。
- [x] v4 在 90,000 步早停，开发集选择 60,000 步的 checkpoint（32/40），最终权重为 28/40。[运行配置](output_model/seabed_ppo_v4/run.json) · [训练日志](nohup_out/seabed_ppo_v4.log)
- [x] 已对两批各 40 个测试种子的 BC、v3 final、v4 best/final 做 A100 配对。合计成功数依次为 49、51、44、49。查看[完整分组指标](技术报告_当前技术路线.md)和[新增评估记录](output_model/seabed_ppo_v4/paired_evaluation/episodes.csv)。

### P1　定位终点附近的超时

- [x] 按 0–90k 每 10k 步统计，开发集曾进入 20 m 的超时数依次为 7、7、7、10、13、10、7、9、12、10。60k best 相对 BC 退化的种子为 8、17、31。在两批测试集上，best 的 33 次超时中有 29 次曾进入 20 m。
- [x] v4 final 的 10 个开发集超时在截止时平均追加 −2.60 的折扣价值。v5 已从同一 BC 启动，仅切换到 800 步硬截止；单环境及批量 CPU/CUDA 的截止步处理已通过回归测试。[v5 配置](output_model/seabed_ppo_v5/run.json) · [v5 日志](nohup_out/seabed_ppo_v5.log)
- [x] v5 在 70,000 步早停。best 与 BC 完全相同，为 29/40 开发集成功。final 降到 23/40，说明硬截止计分没有带来改善。[运行配置](output_model/seabed_ppo_v5/run.json) · [训练日志](nohup_out/seabed_ppo_v5.log)
- [x] 已在 1000–1039、2000–2039、3000–3039 三批地形上完成 BC、v3、v4、v5 配对。120 回合合计成功数为 BC 72、v3 74、v4 best 73、v4 final 74、v5 best 72、v5 final 64。[v5 汇总](output_model/seabed_ppo_v5/paired_evaluation/summary.csv) · [逐回合记录](output_model/seabed_ppo_v5/paired_evaluation/episodes.csv)
- [x] 新训练使用独立的 `--eval-seed`（默认 1,000,000,000）选择 BC、DAgger 与 PPO 权重。v4/v5 对照沿用 0–39，其中 8 个地形也出现在训练首轮。复现这两轮时显式传 `--eval-seed 0`。
- [x] 在 40 个训练地形上做教师接手实验。9 次学生进入 20 m 后仍超时，在首次进入 50 m 时交给教师，9/9 成功；等到 20 m 才交接，4/9 成功。[接手实验](output_model/seabed_ppo_v5/paired_evaluation/teacher_pilot.csv)
- [x] 完成两版终点 BC/DAgger 训练，按开发集分别选出 v1 第 3 轮和 v2 第 4 轮。
- [x] 已启动 `seabed_bc_terminal_v1`。本轮使用训练种子 1、独立开发种子 1,000,000,000、50 m 内样本权重 5，完成 BC/DAgger 后保存 BC checkpoint，不启动 PPO。[运行配置](output_model/seabed_bc_terminal_v1/run.json) · [训练日志](nohup_out/seabed_bc_terminal_v1.log)
- [x] BC/DAgger 已支持 GPU 加速。BC 在显存足够时缓存观测，DAgger 使用多个 CPU 环境批量调用 GPU 策略，保留 `--no-dagger-gpu` CPU 回退路径。
- [x] 在 120 个新地形上配对验收。旧 BC、v1、v2 分别成功 75、66、96 次，曾进入 20 m 后超时分别为 37、33、6 次，碰撞分别为 4、19、18 次。[逐地形结果](output_model/seabed_bc_terminal_v2_gpu/paired_evaluation_20261126/episodes.csv)
- [x] 换用 v2 开发集碰撞最少的第 3 轮，在另 120 个新地形上碰撞比第 4 轮少 13 次，成功也少 47 次。保留第 4 轮为候选。[复核结果](output_model/seabed_bc_terminal_v2_gpu/paired_evaluation_20261126/collision_check/episodes.csv)
- [ ] 以旧 BC 为避碰基线，在独立训练种子中同时复核成功和碰撞，再决定是否用 v2 接续 PPO。
- [ ] 在奖励修复对照完成后，一次只改变一项策略参数。由保存的 checkpoint 回读残差幅度，同时记录 Actor 解冻后的 rollout 数。
- [x] 补齐 v1、v2 各轮开发集成功数，并在评估入口增加同地形基线对照。[技术报告](技术报告_当前技术路线.md)
- [ ] 补齐教师成功率和成功轨迹的平均、最大深度误差。

### P2：定深奖励对照

- [ ] `depth_hold_weight = 0`；
- [ ] `depth_hold_weight = 0.1`；
- [ ] `depth_hold_weight = 0.2`；
- [ ] 比较成功率、碰撞率和深度误差；
- [ ] 防止定深过强导致无法越过高于巡航深度的山体。

### P3：地形难度

- [ ] 低山峰密度；
- [ ] 高峰密度；
- [ ] 高而窄的山峰；
- [ ] 连续山脉和谷地；
- [ ] 每种难度都验证起点到目标可达。

### P4：评估与可视化

- [ ] 开发种子和测试种子严格分离；
- [ ] 最终测试至少 100 个地形种子；
- [x] 已输出 BC、v2、v3 的 40 个测试种子配对表。
- [ ] 选择成功案例、碰撞案例和深度超限案例各若干条；
- [ ] 生成三维地形轨迹图和视频。

## 六、关键代码

- 地形生成：`kinematic_uuv/terrain.py`
- 环境、奖励与观测：`kinematic_uuv/env.py`
- 地形声呐：`kinematic_uuv/sensors.py`
- 教师路径：`kinematic_uuv/dijkstra.py`
- 教师动作：`kinematic_uuv/teacher.py`
- CNN + LSTM + 残差策略：`kinematic_uuv/policy.py`
- 批量运动学与奖励插值：`kinematic_uuv/gpu_batch_env.py`
- PPO 与 BC 动作锚定：`kinematic_uuv/ppo.py`
- 训练流程：`training/train.py`
- BC 数据采集：`training/teacher_data.py`
- DAgger：`training/dagger.py`
- 独立评估：`training/evaluate.py`
- 轨迹诊断：`training/visualize.py`
- 地形预览：`training/visualize_scenes.py`

## 七、容易踩的坑

- 不要把低空贴地飞行当作定深巡航成功；
- 不要把“成功到达”当作唯一选模标准；
- 不要把 Dijkstra 路径或完整代价场暴露给学生；
- 不要把完整高度场或路径泄露给学生；
- 不要混用不同观测维数的旧 checkpoint；
- 不要只增加训练步数，先比较同一 BC 基线和相同种子；
- 不要在没有 GPU 验证时把 CPU 声呐一致性测试当作 CUDA 性能测试；
- 定深约束过强时，高海山可能使任务本身不可行，需要同时检查转弯半径与爬升能力。
