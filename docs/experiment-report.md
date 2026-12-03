# Experiment Report：DMControl dog-run Smoke Test

## 1. 实验目的

验证 TD-MPC2 官方实现能在学校容器云的一张 RTX 4090 上完成端到端最小运行：安装、环境构造、在线采样、replay-buffer 训练、周期评估、checkpoint 保存和 checkpoint 独立评估。

本实验不是论文性能复现。

## 2. 环境

| 项目 | 值 |
|---|---|
| GPU | NVIDIA GeForce RTX 4090 24 GB |
| CPU / 内存 | 10 vCPU / 60 GB |
| Driver | 550.54.14 |
| nvidia-smi CUDA capability | 12.4 |
| Python | 3.11.18 |
| PyTorch | 2.7.1+cu118 |
| Conda | 24.11.3 |
| 持久化盘 | `/root/shared-nvme` |

## 3. 配置

```yaml
task: dog-run
obs: state
steps: 6000
eval_freq: 3000
eval_episodes: 1
enable_wandb: false
save_video: false
compile: false
save_agent: true
exp_name: smoke
mujoco_gl: glfw
```

运行时观测维度 223、动作维度 38、latent dimension 512、可学习参数 5,159,082。总耗时约 5 分 56 秒，退出码 0。

## 4. 训练中评估

| Step | Episode reward |
|---:|---:|
| 0 | 4.239761829376221 |
| 3000 | 10.55888557434082 |
| 6000 | 4.698708534240723 |

每个点只有一个 episode。step 3000 高于 step 0，但 step 6000 又下降，因此不能把该序列解释为稳定学习曲线。它的有效意义是：评估钩子在预期步数运行并写入 CSV。

## 5. Checkpoint

```text
/root/shared-nvme/tdmpc2/repo/tdmpc2/logs/dog-run/1/smoke/models/final.pt
```

文件大小 44,602,671 bytes，约 43 MB。服务器归档中另外保存了 SHA256 文件；因当前记录没有显示具体哈希，本仓库不填写猜测值。

## 6. 独立评估

使用 `evaluate.py` 从 `final.pt` 加载模型并运行 5 episodes，评估成功完成，日志保存在 `independent-evaluation.log`。这证明 checkpoint 不只是“文件存在”，而是能够被官方评估入口读取和执行。

## 7. 实验中解决的工程问题

1. 找到 `docker/environment.yaml` 中的官方依赖定义；
2. 解除基础镜像 `PIP_CONSTRAINT` 导致的 Torch 冲突；
3. 将长时间停滞的 Conda/pip 安装拆分；
4. 通过官方源和 `--no-cache-dir` 解决 wheel hash mismatch；
5. 修复新 Jupyter Terminal 未激活项目环境的问题；
6. 从环境工厂统一异常追到 EGL 初始化错误；
7. 使用 `MUJOCO_GL=glfw` 跑通 state-only 无视频训练。

## 8. 可以得出的结论

- 当前环境能够安装并导入运行 TD-MPC2 所需的核心依赖；
- DMControl `dog-run` 能通过官方训练入口运行；
- 在线采样、buffer、update、eval、save 链路有效；
- checkpoint 能通过官方评估入口重新加载；
- 已具备继续读源码和设计小规模实验的工程基础。

## 9. 不能得出的结论

- 不能声称复现论文结果；
- 不能声称 reward 已稳定提升；
- 不能声称模型达到论文性能；
- 不能声称 RGB、多任务或其他环境可直接运行；
- 不能声称修改或从零实现了算法；
- 不能用单随机种子、单 episode 评估支持算法优劣结论。

## 10. 阶段结论

准确总结：

> Ran and inspected the official TD-MPC2 implementation.

更完整的工程表述：

> Completed an end-to-end TD-MPC2 official-code smoke test on DMControl dog-run, including dependency setup, online interaction, replay-buffer training, checkpointing, and standalone evaluation on a single RTX 4090.
