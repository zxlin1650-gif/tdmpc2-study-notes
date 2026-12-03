# TD-MPC2 架构与源码阅读笔记

本笔记面向“已经把官方代码跑通，但还没有逐行读完”的阶段。目标是能解释主要模块做什么、数据如何流动、训练与规划如何连接，而不是一次理解所有工程细节。

> 源码会随官方仓库更新。阅读时应结合实验归档中的 `git-commit.txt`，并用搜索定位类名和函数名，不要长期依赖固定行号。

## 1. 一张图理解 TD-MPC2

```text
observation o_t
      │
      ▼
   encoder
      │ latent state z_t
      ├──────────────► policy prior π(z_t)
      │
 action a_t
      │
      ▼
latent dynamics f(z_t, a_t) ─────► predicted next latent z_{t+1}
      │
      ├──────────────► reward prediction r(z_t, a_t)
      └──────────────► value/Q estimation Q(z_t, a_t)

planning: use model predictions to score candidate action sequences
training: use replay-buffer transitions to update all learned components
```

TD-MPC2 不需要把未来像素完整重建出来。它学习一个对控制有用的 latent space，并在 latent space 中预测、估值和规划。

## 2. 本次 dog-run 的关键形状

从本次实际运行配置和模型输出确认：

| 对象 | 形状/维度 | 含义 |
|---|---:|---|
| state observation | 223 | 环境观测向量 |
| latent state | 512 | encoder 输出表示 |
| action | 38 | dog 控制维度 |
| dynamics 输入 | 550 | 512 latent + 38 action |
| reward logits | 101 | 分布式标量预测 bins |
| Q logits | 101 | 分布式价值预测 bins |
| policy output | 76 | 38 维均值 + 38 维尺度参数 |
| Q ensemble | 5 | 多个 Q 估计器 |
| learnable parameters | 5,159,082 | 本次 5M 模型实例 |

这些形状是理解 forward path 的好锚点。遇到代码时先问：“这个张量在表里对应什么？”

## 3. Encoder

**作用**：把原始 observation 编码成 latent state `z_t`。

对 state observation，输入是拼接后的状态向量；对 RGB observation，通常需要卷积视觉编码器。统一的 latent representation 让后续 dynamics、reward、Q 和 policy 不必直接处理不同类型的原始观测。

源码阅读时关注：

- state 与 pixel observation 是否走不同分支；
- encoder 输出如何归一化；
- `latent_dim` 如何进入网络构造；
- encoder 的学习率是否通过 `enc_lr_scale` 单独缩放；
- 多任务时 task embedding 如何参与编码。

可用搜索：

```bash
rg -n "encoder|enc_lr_scale|latent_dim|simnorm" tdmpc2
```

## 4. Latent Dynamics

**作用**：预测执行动作后的下一 latent state：

```text
z_hat_(t+1) = f(z_t, a_t)
```

本次输入维度是 `512 + 38 = 550`。模型不是直接复制环境物理引擎，而是在经验数据上学习对控制和价值预测有用的状态转移。

训练时，预测的下一 latent 会与下一 observation 经 encoder 得到的 latent target 对齐，这对应 consistency 类损失。规划时，dynamics 被反复展开，形成短 horizon 的 imagined trajectory。

阅读重点：

- latent 和 action 在哪里拼接；
- dynamics 每次 rollout 返回什么；
- consistency loss 的 target 是否停止梯度；
- rollout 多步时 latent 如何递推；
- task embedding 是否被拼接或调制。

## 5. Reward Prediction

**作用**：从 latent-action 对预测即时奖励。

规划需要比较候选动作序列，不能每一步都调用真实环境，因此必须让 learned model 提供 imagined reward。TD-MPC2 使用分布式标量表示，而不是只回归一个无界实数；本次 reward head 输出 101 个 logits，再解码为标量。

阅读重点：`num_bins=101`、`vmin=-10`、`vmax=10`、标量到分布及分布到标量的转换、`reward_coef` 如何进入总损失。

## 6. Value / Q Estimation

**作用**：估计某 latent state 下采取动作后的长期回报。

短 horizon planning 只能显式累加前几步 reward，因此在 rollout 末端需要 Q/value 估计补上更远未来。模型使用 Q ensemble；本次 `num_q=5`。ensemble 能缓解单一估计器误差，并为目标构造或保守估值提供多个预测。

阅读重点：

- Q 网络的输入是否也是 latent + action；
- 101-bin logits 如何转为标量 Q；
- target Q 网络如何更新；
- `tau=0.01` 的软更新位置；
- discount 如何随任务 episode length 等信息确定；
- 多 Q 中哪些用于训练 target、哪些用于规划评分。

## 7. Policy Prior

虽然阶段清单没有单列 policy，但它对 TD-MPC2 的高效规划很重要。policy 根据 latent 输出动作分布参数。本次 38 维动作对应 76 维输出，可理解为每个动作维度的均值和尺度相关参数。

policy 的两个主要用途：

1. 训练一个能够直接给出合理动作的策略；
2. 在规划时提供一部分候选轨迹，减少纯随机采样的浪费。

阅读 `num_pi_trajs`、`log_std_min/max`、entropy coefficient，以及动作采样后如何限制在合法范围。

## 8. Planning

**作用**：在当前 latent 上搜索一段动作序列，执行第一步，然后下一环境步重新规划。

本次默认配置中可见：

| 参数 | 值 | 直觉 |
|---|---:|---|
| iterations | 6 | 反复更新候选分布 |
| num_samples | 512 | 每轮候选序列数 |
| num_elites | 64 | 用于更新分布的高分候选 |
| num_pi_trajs | 24 | 来自 policy prior 的候选 |
| horizon | 3 | learned model 显式展开长度 |
| temperature | 0.5 | elite 加权强度相关参数 |

可以把它理解为：

1. encoder 得到当前 `z_t`；
2. 从高斯分布和 policy prior 采样动作序列；
3. 用 latent dynamics 展开；
4. 累加 predicted reward；
5. 在末端加 Q estimate；
6. 选 elite trajectories 更新动作分布；
7. 重复若干轮；
8. 执行最终序列的第一个动作。

阅读源码时重点追踪“候选动作张量的 shape”和“哪一步只执行第一个 action”。

## 9. Replay Buffer

**作用**：保存环境交互得到的 transition 或 episode 片段，为模型更新提供训练序列。

在线训练不是收到一条 transition 就立刻只训练一次。典型流程是先收集 seed data，再从 buffer 采样 batch，进行多次梯度更新，并继续边交互边训练。

本次 smoke run 把 `buffer_size` 约束为 6,000，以覆盖短实验的全部数据；日志在约 2,500 seed steps 后出现 `Pretraining agent on seed data...`。

阅读重点：

- buffer 存 observation、action、reward、termination 的格式；
- episode boundary 如何处理；
- batch 是否包含连续多步序列；
- device transfer 在哪里发生；
- `episodic=false` 时 termination 如何参与或不参与训练。

## 10. Training Loop

官方在线训练入口可沿以下路径理解：

```text
train.py
  ├── Hydra 读取 config
  ├── make_env(cfg)
  ├── 创建 agent / buffer / logger
  └── OnlineTrainer.train()
        ├── 定期 evaluate
        ├── agent.act()：规划或策略动作
        ├── env.step()
        ├── transition → replay buffer
        ├── seed 阶段后 agent.update()
        ├── 写 CSV / 可选 W&B
        └── 保存 final checkpoint
```

阅读 `online_trainer.py` 时，不要从第一行开始死磕。先标出：

- 主循环变量是哪一个 step；
- evaluation condition；
- seed_steps condition；
- update 调用；
- episode reset；
- logger 调用；
- model save 调用。

## 11. 损失函数的概念拆分

从配置可看到：

- `reward_coef=0.1`：reward prediction；
- `value_coef=0.1`：Q/value prediction；
- `termination_coef=1`：episodic termination prediction；
- `consistency_coef=20`：predicted latent 与 encoded next latent 的一致性。

理解时先把每个 loss 对应到一个 head 或一条训练信号，再看它们如何加权。无需一开始就记住所有稳定训练技巧。

## 12. 推荐源码追踪任务

### 任务 A：一次环境交互

从 `trainer` 的主循环追踪：observation → `agent.act` → planning → action → `env.step` → buffer。

### 任务 B：一次 update

从 buffer sample 追踪：batch → encoder → latent rollout → reward/Q/consistency loss → backward → optimizer step → target update。

### 任务 C：一次 evaluation

从 `evaluate.py` 追踪：加载 checkpoint → 恢复 config/model → 创建环境 → 多 episode rollout → 结果记录。

建议每个任务画一张只包含函数名、输入 shape 和输出 shape 的图。能独立讲清这三条路径，已经达到“读懂主要模块”的阶段目标。

## 13. 当前应该会回答的问题

- 为什么 world model 不必重建全部像素？
- encoder 和 dynamics 的训练信号分别来自哪里？
- reward prediction 与 Q estimation 在 planning 中各负责什么？
- 为什么 planning horizon 很短仍可考虑长期回报？
- policy prior 为什么能降低规划成本？
- replay buffer 为什么要存连续序列？
- seed data 阶段和正式在线更新阶段有什么区别？
- checkpoint 独立评估为什么比训练日志中的周期评估更有说服力？

如果这些问题还不能脱离笔记回答，就继续围绕三条源码路径阅读，而不是扩展到所有环境配置。
