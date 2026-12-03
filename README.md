# TD-MPC2 Official Implementation Study Notes

一份基于 TD-MPC2 官方实现的、可复查的工程学习记录。该仓库记录了我在单张 RTX 4090 上完成环境配置、依赖排错、DMControl `dog-run` 最小训练、checkpoint 保存与独立评估的全过程。

> 项目定位：**reproducible implementation study / engineering walkthrough**。
>
> 本仓库不是 TD-MPC2 的从零实现，也没有复现论文中的完整训练预算或最终性能结果。因此准确表述是：**Ran and inspected the official TD-MPC2 implementation.**

## 完成了什么

| 项目 | 本次结果 |
|---|---|
| 官方代码安装 | 成功 |
| 官方训练入口启动 | 成功 |
| 最小环境 | DMControl `dog-run`，state observation |
| 训练步数 | 6,000 environment steps |
| 训练耗时 | 约 5 分 56 秒 |
| GPU | NVIDIA GeForce RTX 4090 24 GB |
| checkpoint | 成功生成，约 43 MB |
| 训练中评估 | step 0 / 3000 / 6000 |
| checkpoint 独立评估 | 5 episodes，成功运行 |
| 完整运行记录 | 已归档配置、环境、日志和结果 |

## 关键结果

本次 smoke test 的训练中评估结果如下：

| Step | Episode reward |
|---:|---:|
| 0 | 4.239761829376221 |
| 3000 | 10.55888557434082 |
| 6000 | 4.698708534240723 |

这些数据只说明训练、评估和日志链路能够端到端运行。每个评估点只有 1 个 episode，且训练步数很少，方差很大，**不能据此声称性能提升或论文结果复现**。

原始小型结果文件见 [`results/eval.csv`](results/eval.csv)。

## 仓库结构

```text
tdmpc2-study-notes/
├── README.md
├── LICENSE
├── .gitignore
├── configs/
│   └── dog-run-smoke.yaml
├── docs/
│   ├── setup-and-smoke-test.md
│   ├── architecture-notes.md
│   ├── troubleshooting.md
│   ├── experiment-report.md
│   └── limitations-and-next-steps.md
├── scripts/
│   ├── activate_env.sh
│   ├── verify_environment.sh
│   ├── train_smoke.sh
│   ├── evaluate_checkpoint.sh
│   └── archive_run.sh
└── results/
    ├── eval.csv
    └── environment-summary.txt
```

## 快速开始

本仓库不复制 TD-MPC2 官方源码。请先克隆官方仓库，并将代码和 Conda 环境放在持久化磁盘：

```bash
mkdir -p /root/shared-nvme/tdmpc2
cd /root/shared-nvme/tdmpc2
git clone https://github.com/nicklashansen/tdmpc2.git repo
```

官方依赖定义位于 `docker/environment.yaml`，而不是仓库根目录的 `requirements.txt`。本次环境路径为：

```text
/root/shared-nvme/envs/tdmpc2
```

激活环境并验证：

```bash
source scripts/activate_env.sh
bash scripts/verify_environment.sh
```

启动与本次记录一致的 smoke test：

```bash
bash scripts/train_smoke.sh
```

对最终 checkpoint 进行独立评估：

```bash
bash scripts/evaluate_checkpoint.sh \
  /root/shared-nvme/tdmpc2/repo/tdmpc2/logs/dog-run/1/smoke/models/final.pt
```

脚本默认使用服务器无桌面场景下实际验证成功的 `MUJOCO_GL=glfw`。本次只验证了 state observation，并关闭视频保存。

## 阅读顺序

1. [`docs/setup-and-smoke-test.md`](docs/setup-and-smoke-test.md)：从实例、环境到训练与评估。
2. [`docs/troubleshooting.md`](docs/troubleshooting.md)：依赖、Conda、PyTorch 和 MuJoCo 的真实排错过程。
3. [`docs/architecture-notes.md`](docs/architecture-notes.md)：encoder、latent dynamics、reward、value、planning、buffer 和 training loop。
4. [`docs/experiment-report.md`](docs/experiment-report.md)：一页式实验报告和结论边界。
5. [`docs/limitations-and-next-steps.md`](docs/limitations-and-next-steps.md)：距离完整复现还差什么，以及下一步怎么学。

## 已验证范围

- Linux 容器中的单张 RTX 4090。
- Python 3.11.18 与 PyTorch 2.7.1+cu118。
- DMControl `dog-run`。
- state observation：shape `(223,)`。
- action dimension：38。
- 官方 online training loop。
- replay buffer、seed data、训练更新、周期评估、checkpoint 保存。
- 从保存的 checkpoint 启动独立评估。

## 未验证范围

- 论文级长训练和论文曲线。
- 多随机种子统计。
- RGB observation。
- 视频渲染与保存。
- `mt30` / `mt80` 多任务训练。
- Meta-World、ManiSkill2、MyoSuite 等其他环境。
- 任何 SOTA 或与论文表格的数值对齐。

## 主要工程收获

- 会区分 GPU driver 支持的 CUDA 版本与 PyTorch wheel 自带的 CUDA runtime。
- 会定位基础镜像中的 `PIP_CONSTRAINT` 对 pip 解析造成的影响。
- 会判断 Conda 是否真正卡死，而不是只看终端是否有输出。
- 会用最小导入、环境直接构造和完整 traceback 分层定位问题。
- 会区分环境本身能创建，与项目环境封装能够创建之间的差异。
- 会在无桌面服务器上诊断 MuJoCo/OpenGL backend 问题。
- 会保存 commit、resolved config、依赖快照、硬件信息、日志、结果和 checkpoint 校验值。

## 可用于简历的准确表述

> Ran and inspected the official TD-MPC2 implementation on a single RTX 4090; completed an end-to-end DMControl dog-run smoke test covering online data collection, replay-buffer training, checkpointing, and standalone evaluation. Diagnosed and resolved PyTorch dependency constraints and headless MuJoCo rendering issues.

不要写成：

- Reproduced TD-MPC2
- Reimplemented TD-MPC2
- Reproduced paper results
- Achieved state-of-the-art performance

## 上游项目与论文

- Official implementation: <https://github.com/nicklashansen/tdmpc2>
- Paper: *TD-MPC2: Scalable, Robust World Models for Continuous Control*

本仓库不包含上游源码、模型权重或数据集。TD-MPC2 的名称、论文与官方实现归原作者所有；使用上游代码时请遵循其许可证。

## License

本仓库中原创的笔记和辅助脚本使用 MIT License，详见 [`LICENSE`](LICENSE)。该许可证不覆盖 TD-MPC2 官方源码、模型权重或数据集。
