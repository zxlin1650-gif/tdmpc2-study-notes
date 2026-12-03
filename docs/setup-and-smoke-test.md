# TD-MPC2 环境搭建与 Smoke Test

本文记录一次真实完成的 TD-MPC2 官方实现最小运行流程。目标不是立即复现论文结果，而是证明以下链路完整可用：

```text
官方代码 → 独立环境 → DMControl 任务 → 在线采样 → replay buffer
→ 模型更新 → 周期评估 → checkpoint → 独立评估 → 实验归档
```

## 1. 计算资源与目录规划

本次已验证资源：RTX 4090 24 GB、10 vCPU、60 GB 内存、NVIDIA driver 550.54.14；`nvidia-smi` 显示 CUDA Version 12.4。50 GB 持久化共享盘挂载于 `/root/shared-nvme`。

只使用一个容器时，课程项目和研究项目应使用不同目录、不同 Conda 环境：

```text
/root/shared-nvme/
├── envs/
│   ├── course-project/
│   └── tdmpc2/
├── exp3/                    # 原课程作业
└── tdmpc2/
    ├── repo/                # 官方代码
    ├── records/             # 可长期保存的运行记录
    └── runs/                # 临时运行输出（可选）
```

这能避免依赖互相污染，并确保容器关机后关键文件仍在。

## 2. 基础检查

```bash
nvidia-smi
df -h
ls -la /root/shared-nvme
conda --version
ps -ef | grep -E 'python|train|eval' | grep -v grep
```

确认 GPU 可见、共享盘空间足够、没有遗留训练进程。driver 所报告的 CUDA capability 与 PyTorch wheel 自带的 CUDA runtime 不是同一个概念。

## 3. 官方代码和入口

```bash
mkdir -p /root/shared-nvme/tdmpc2
cd /root/shared-nvme/tdmpc2
git clone https://github.com/nicklashansen/tdmpc2.git repo
cd repo
```

| 文件 | 作用 |
|---|---|
| `docker/environment.yaml` | 官方 Conda/pip 依赖定义 |
| `tdmpc2/config.yaml` | Hydra 主配置 |
| `tdmpc2/train.py` | 训练入口 |
| `tdmpc2/evaluate.py` | 评估入口 |
| `tdmpc2/trainer/online_trainer.py` | 单任务在线训练循环 |
| `tdmpc2/trainer/offline_trainer.py` | 多任务离线训练循环 |

根目录没有 `requirements.txt` 不代表缺少依赖清单；官方文件位于 `docker/environment.yaml`。

## 4. 激活 Conda 环境

JupyterLab 新 Terminal 可能没有加载 Conda shell function：

```bash
source /base/mambaforge/etc/profile.d/conda.sh
conda activate /root/shared-nvme/envs/tdmpc2

echo "CONDA_PREFIX=$CONDA_PREFIX"
which python
python --version
```

本次正确结果为 `/root/shared-nvme/envs/tdmpc2/bin/python` 和 Python 3.11.18。每次新开 Terminal 都应验证，不要仅凭命令提示符猜测环境。

## 5. 依赖安装中的关键处理

基础镜像设置了 `PIP_CONSTRAINT=/etc/pip/constraint.txt`，将 Torch 约束为预装 NVIDIA 开发版本，与官方请求的 `torch==2.7.1` 冲突。安装前在同一 shell 中执行：

```bash
unset PIP_CONSTRAINT
unset UV_CONSTRAINT
```

完整 `conda env update` 曾在 pip 阶段停滞约 1 小时 38 分钟，因此最终拆分安装步骤。PyTorch wheel 出现 hash mismatch 后，使用官方源并禁用缓存重新下载成功：

```bash
python -m pip install --no-cache-dir torch==2.7.1 \
  --index-url https://download.pytorch.org/whl/cu118
```

最终验证：PyTorch 2.7.1+cu118、CUDA available 为 True、GPU 为 RTX 4090、`pip check` 无损坏依赖。未来安装仍应以当时官方环境文件和 PyTorch 官方 wheel 为准，不应机械照搬版本。

## 6. 严格验证环境

```bash
cd /root/shared-nvme/tdmpc2/repo/tdmpc2

python - <<'PY'
import torch
import gymnasium
import hydra
import dm_control
import mujoco
import tensordict
import torchrl

print("Imports: OK")
print("Torch:", torch.__version__)
print("CUDA:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
PY

python -m pip check
python train.py --help
```

`train.py --help` 能显示 Hydra 的 `task`、`steps`、`batch_size`、`latent_dim`、`horizon` 等配置，说明入口和配置系统已连通。

## 7. 单独验证 DMControl

```bash
python - <<'PY'
from dm_control import suite

print("dog-run registered:", ("dog", "run") in suite.ALL_TASKS)
env = suite.load(domain_name="dog", task_name="run")
time_step = env.reset()
print("Environment created: OK")
print("Observation keys:", list(time_step.observation.keys()))
print("Action spec:", env.action_spec())
PY
```

本次任务已注册、环境能创建、action shape 为 38。`DISPLAY environment variable is missing` 的 GLFW warning 不等于 state-only 环境创建失败。

## 8. 启动 Smoke Test

```bash
cd /root/shared-nvme/tdmpc2/repo/tdmpc2

set -o pipefail
RUN_LOG="/root/shared-nvme/tdmpc2/records/smoke-dog-run-$(date +%Y%m%d-%H%M%S).log"

MUJOCO_GL=glfw \
HYDRA_FULL_ERROR=1 \
python train.py \
  task=dog-run \
  obs=state \
  steps=6000 \
  eval_freq=3000 \
  eval_episodes=1 \
  enable_wandb=false \
  save_video=false \
  compile=false \
  save_agent=true \
  exp_name=smoke \
  2>&1 | tee "$RUN_LOG"

STATUS=\${PIPESTATUS[0]}
echo "TRAIN_EXIT_CODE=$STATUS"
echo "LOG=$RUN_LOG"
```

`pipefail` 与 `PIPESTATUS[0]` 用来保留 Python 的真实退出码，避免 `tee` 成功掩盖训练失败。

6,000 steps 是工程 smoke test，不是正式训练。它覆盖了环境初始化、seed data、replay buffer、模型更新、周期评估和 checkpoint。本次约在 2,500 seed steps 后出现 `Pretraining agent on seed data...`，总耗时约 5 分 56 秒，退出码为 0。

## 9. 检查产物

```bash
WORK_DIR=/root/shared-nvme/tdmpc2/repo/tdmpc2/logs/dog-run/1/smoke

find "$WORK_DIR" -maxdepth 4 -type f \
  -printf '%TY-%Tm-%Td %TH:%TM  %10s bytes  %p\n' | sort
cat "$WORK_DIR/eval.csv"
ls -lh "$WORK_DIR/models/final.pt"
```

本次生成 `eval.csv`（92 bytes）和 `models/final.pt`（44,602,671 bytes，约 43 MB），训练中评估发生在 step 0、3000、6000。

## 10. 独立评估

必须从保存的 checkpoint 单独启动评估，不能把训练时打印过 reward 当作完成独立评估：

```bash
cd /root/shared-nvme/tdmpc2/repo/tdmpc2

MUJOCO_GL=glfw \
HYDRA_FULL_ERROR=1 \
python evaluate.py \
  task=dog-run \
  checkpoint=/root/shared-nvme/tdmpc2/repo/tdmpc2/logs/dog-run/1/smoke/models/final.pt \
  eval_episodes=5 \
  save_video=false \
  compile=false
```

本次独立评估成功运行 5 episodes。具体输出已保存在服务器的 `independent-evaluation.log`；当前仓库不虚构对话中未保留的统计值。

## 11. 完整归档

归档目录为 `/root/shared-nvme/tdmpc2/records/stage5-smoke-dog-run`，包含：

```text
checkpoint-sha256.txt
conda-environment.yaml
git-commit.txt
git-status.txt
independent-evaluation.log
nvidia-smi.txt
pip-freeze.txt
resolved-train-config.yaml
training-eval.csv
```

`git-status.txt` 为 0 字节，说明实验时官方仓库没有未提交修改。SHA256 文件已在服务器保存，但当前对话未显示具体哈希，因此本仓库不编造它。

## 12. 关机前检查

```bash
ps -ef | grep -E 'python (train|evaluate)\.py' | grep -v grep
ls -lh /root/shared-nvme/tdmpc2/repo/tdmpc2/logs/dog-run/1/smoke/models/final.pt
find /root/shared-nvme/tdmpc2/records/stage5-smoke-dog-run \
  -maxdepth 1 -type f -printf '%f  %s bytes\n' | sort
sync
```

没有训练/评估进程、checkpoint 和归档存在、`sync` 完成后即可关闭按时计费实例。JupyterLab 的后台服务进程不等于训练仍在运行。
