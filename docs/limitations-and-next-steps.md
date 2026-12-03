# 局限与下一步

## 当前完成度

阶段 5 的工程通过标准已经完成：能安装官方代码、启动训练、看到日志和 checkpoint、运行评估，并能指出主要模块的用途。

但这只是“官方实现跑通与检查”，不是完整论文复现。二者差别主要在训练预算、统计严谨性、基线比较和结果对齐。

## 尚未完成

### 1. 论文级训练

本次只有 6,000 steps，而 README 示例中的 `dog-run` 正式训练命令使用百万级 steps。短运行只适合验证代码链路，无法代表算法最终性能。

### 2. 多随机种子

只有 seed 1 的单次运行。强化学习方差较大，可靠曲线通常需要多个 seeds，报告均值、标准差或置信区间。

### 3. 足够的评估 episodes

训练中每个评估点只有 1 episode。它适合 smoke test，不适合评价性能。后续应统一使用更多 episodes，并保持评估协议一致。

### 4. 官方 checkpoint 对照

尚未下载并评估官方同任务 checkpoint，因此没有验证当前环境中的官方预训练模型表现，也没有建立“本地短训练 vs 官方模型”的参考差距。

### 5. RGB 与视频路径

本次只运行 `obs=state` 和 `save_video=false`。像素 encoder、图像预处理、视频渲染、无头图形后端仍未验证。

### 6. 多任务与其他任务域

尚未验证 `mt30`、`mt80`、Meta-World、ManiSkill2、MyoSuite 或扩展 Gymnasium 任务。它们可能需要额外数据集、模型和依赖。

### 7. 源码级独立修改

目前以阅读和追踪官方代码为主，尚未实现一个有明确假设、受控变量和实验对照的算法修改。

## 推荐学习路线

### Step 1：完成三条源码追踪

分别画出并讲清：

1. 一次 action planning：observation → encoder → plan → action；
2. 一次 update：buffer sample → losses → optimizer → target update；
3. 一次 evaluation：load checkpoint → rollout → aggregate result。

每张图标出函数名、张量 shape 和所在文件。完成后，应能不看源码口述 encoder、dynamics、reward、Q、policy 和 planner 的连接方式。

### Step 2：评估官方 checkpoint

选择官方 `dog-run` 单任务 checkpoint，按官方要求确认 `model_size`，运行固定数量 episodes。记录下载来源、文件校验值、命令、commit 和结果。这样能区分“环境有问题”与“短训练模型能力有限”。

### Step 3：做 50k–100k steps 小规模实验

在算力券允许时，将步数扩大到足以看到更连续的趋势，但仍不要直接跳到 7M。建议：

- 至少 3 个随机种子；
- 固定评估 episodes；
- 每次保存 resolved config；
- 绘制 mean ± std；
- 记录 wall-clock、显存和 checkpoint 大小。

### Step 4：选择一个受控 ablation

比“先完整复现所有论文实验”更适合学习的实验，例如：

- planning horizon：1 / 3 / 5；
- num_samples：128 / 512；
- policy trajectories 开启与减少；
- consistency loss coefficient 的小范围变化；
- MPC 与 policy-only evaluation 对比。

一次只改一个主要变量，固定种子、任务、步数和评估协议。先写假设，再跑实验，最后解释机制而不只是比较数字。

### Step 5：验证 RGB 路径

在 state 版本稳定后，再运行一个短 `obs=rgb` smoke test。重点检查视觉 encoder、图像 tensor shape、显存、帧堆叠和无头视频保存。不要同时切换任务、模型大小和 observation 类型。

## GitHub 仓库后续可以增加什么

- 源码流程图和模块调用图；
- 官方 checkpoint 评估报告；
- 多种子训练曲线；
- 单变量 ablation 配置与结果；
- 对应 commit 的代码阅读注释；
- 一页英文项目总结。

不要上传：模型大文件、W&B key、学校平台凭据、容器 ID、私人路径或未经许可的数据集。

## 达到实习或 RA 可展示水平的判断

仅把代码跑通，证明基础工程执行力；进一步做到以下四点，项目才更有研究展示价值：

1. 能准确画出并解释算法的数据流；
2. 能设计一个可证伪的小实验；
3. 能用多种子和统一评估协议报告结果；
4. 能分析失败案例和局限，而不是只展示最好曲线。

## 推荐公开表述

当前可写：

> Ran and inspected the official TD-MPC2 implementation on a single RTX 4090 and documented a reproducible DMControl dog-run smoke-test workflow.

完成多种子小实验和受控 ablation 后，可以写成“conducted a controlled empirical study of ...”。只有真正对齐论文训练设置和统计结果后，才考虑使用“reproduced selected results”这类更强表述。
