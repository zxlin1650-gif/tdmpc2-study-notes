# Troubleshooting：真实问题、根因与解决方法

本文只记录本次实际遇到并定位的问题。通用原则是：先确认解释器和进程，再做最小复现，读取完整 traceback，最后只修改根因。

## 1. 根目录没有 requirements.txt

**症状**：仓库根目录没有 `requirements.txt`，容易误以为官方缺少依赖清单。

**根因**：官方把环境定义放在 `docker/environment.yaml`。

**诊断**：

```bash
find . -maxdepth 3 -type f | sort
grep -nE 'conda|environment|pip|torch' README.md docker/environment.yaml
```

**解决**：以官方 `docker/environment.yaml` 为依赖来源。

**不要做**：不要凭记忆创建一个 `requirements.txt` 并把它当作官方清单。

## 2. Torch 精确版本冲突

**症状**：

```text
The user requested torch==2.7.1
The user requested (constraint) torch==2.7.0a0+...nv25.3
ResolutionImpossible
```

**根因**：基础镜像设置了 `PIP_CONSTRAINT=/etc/pip/constraint.txt`，强制 pip 使用预装的 NVIDIA Torch 开发版本，与官方依赖冲突。

**诊断**：

```bash
env | grep -E 'PIP|UV'
python -m pip config debug
python -m pip index versions torch --timeout 15
```

**解决**：在安装命令所在的同一 shell 中执行：

```bash
unset PIP_CONSTRAINT
unset UV_CONSTRAINT
```

**不要做**：不要同时要求 pip 安装两个互斥的精确 Torch 版本，也不要误判成 GPU 硬件不兼容。

## 3. Conda 长时间停在 pip dependencies

**症状**：`conda env update` 超过一小时没有新输出。进程存在，但环境目录约 262 MB 且不再增长。

本次真实观测：Conda elapsed 约 1:38:52、CPU 约 0.5%；pip elapsed 约 1:38:22、CPU 约 1.1%。

**诊断**：

```bash
ps -ef | grep -E 'conda|pip|python' | grep -v grep
ps -p PID1,PID2 -o pid,ppid,stat,etime,time,%cpu,%mem,cmd
du -sh /root/shared-nvme/envs/tdmpc2
df -h /root/shared-nvme
```

`STAT=Sl+` 只表示进程存在、处于可中断睡眠、多线程且属于前台进程组，不代表正在高效工作。低 CPU、目录不增长和长时间无安装输出表明 pip 子阶段可能停在解析、下载或缓存处理。

**解决**：停止已确认停滞的安装，拆分 Conda 与 pip 阶段，先单独安装最大的 Torch wheel，使进度和错误更透明。

**不要做**：不要因为 `ps` 中还有进程就无限等待。

## 4. PyTorch wheel hash mismatch

**症状**：pip 报告下载文件的哈希与索引元数据不一致。

**根因判断**：本次最符合现象的是不完整或污染的下载缓存，而不是 TD-MPC2 代码错误。

**解决**：

```bash
python -m pip install --no-cache-dir torch==2.7.1 \
  --index-url https://download.pytorch.org/whl/cu118
```

**验证**：

```bash
python - <<'PY'
import torch
print(torch.__version__)
print(torch.cuda.is_available())
print(torch.cuda.get_device_name(0))
PY
```

本次得到 `2.7.1+cu118`、CUDA available 为 True、GPU 为 RTX 4090。

## 5. conda activate 报 conda init

**症状**：`CondaError: Run 'conda init' before 'conda activate'`。

**根因**：当前 Jupyter Terminal 没加载 Conda shell function。

**解决**：

```bash
source /base/mambaforge/etc/profile.d/conda.sh
conda activate /root/shared-nvme/envs/tdmpc2
```

随后检查 `CONDA_PREFIX`、`which python` 和 `python --version`。

## 6. 新 Terminal 缺少 gymnasium

**症状**：`ModuleNotFoundError: No module named 'gymnasium'`，同时 Torch 显示为基础镜像的 `2.7.0a0+...nv25.03`，不是项目环境中的 `2.7.1+cu118`。

**根因**：新 Terminal 使用 base Python，没有激活 TD-MPC2 环境。

**解决**：重新 source Conda hook 并激活正确 prefix。每次新 Terminal 都执行 `scripts/activate_env.sh` 或手工确认解释器。

**不要做**：不要在 base 环境继续安装 gymnasium，这会产生第二套不完整依赖并污染课程环境。

## 7. Hydra 只报 Failed to make environment

**症状**：

```text
ValueError: Failed to make environment "dog-run": please verify that
dependencies are installed and that the task exists.
```

但 `dm_control.suite.load("dog", "run")` 又能成功。

**根因**：TD-MPC2 环境工厂捕获底层异常并抛出统一错误。它只说明项目封装创建失败，不能证明任务不存在。完整追踪最终定位到：

```text
AttributeError: 'NoneType' object has no attribute 'eglQueryString'
```

**诊断顺序**：

1. 确认 `("dog", "run") in suite.ALL_TASKS`；
2. 直接调用 `suite.load`；
3. 设置 `HYDRA_FULL_ERROR=1`；
4. 直接调用 TD-MPC2 `make_env`，读取底层 traceback；
5. 检查 `MUJOCO_GL`、`PYOPENGL_PLATFORM` 和 DISPLAY。

**解决**：本次容器最终采用：

```bash
unset PYOPENGL_PLATFORM
export MUJOCO_GL=glfw
```

然后以 `obs=state`、`save_video=false` 训练成功。

**边界**：这只证明 glfw 对本次容器和 state-only smoke test 可用。其他无头服务器可能需要 EGL、OSMesa、Xvfb 或管理员提供图形库。

## 8. DISPLAY missing 是否需要图形桌面

**症状**：`GLFWError: X11: The DISPLAY environment variable is missing`。

**解释**：JupyterLab 足以运行命令行训练，不需要切换到桌面窗口。warning 表示 GLFW 找不到传统 X11 显示器，是否致命取决于程序是否必须创建可见窗口或渲染图像。

本次直接加载 DMControl state environment 成功，训练在 `MUJOCO_GL=glfw` 和 `save_video=false` 下也成功。因此：

- JupyterLab 是操作界面；
- MuJoCo GL backend 是仿真渲染后端；
- CUDA 计算与可见显示窗口是不同问题。

## 9. mani_skill2 或旧 gym 缺失

TD-MPC2 支持多个任务域，各环境有不同可选依赖。DMControl `dog-run` 不需要 ManiSkill2。当前目标应按任务边界验证；未来真正运行 ManiSkill2 或其他 Gym 任务时再安装对应依赖，不要为“所有 import 都通过”破坏当前稳定环境。

## 10. 训练没有新输出，如何判断

```bash
nvidia-smi
ps -ef | grep -E 'train.py|evaluate.py' | grep -v grep
du -sh /root/shared-nvme/tdmpc2/repo/tdmpc2/logs
tail -n 50 /root/shared-nvme/tdmpc2/records/*.log
```

正常信号包括：Python 训练进程存在、GPU 显存或利用率变化、日志继续追加、工作目录出现 eval 或 model 文件。不要把“终端光标不动”当成唯一判断标准。

## 11. 管道中的真实退出码

输出经 `tee` 保存时，普通 `$?` 可能只得到 `tee` 的状态：

```bash
set -o pipefail
python train.py ... 2>&1 | tee run.log
STATUS=\${PIPESTATUS[0]}
echo "TRAIN_EXIT_CODE=$STATUS"
```

本次成功标准同时包括：`TRAIN_EXIT_CODE=0`、`eval.csv` 存在、`final.pt` 存在，以及独立评估成功。

## 12. 可复用排错顺序

1. **身份**：`which python`、`CONDA_PREFIX`、版本是否正确；
2. **资源**：GPU、磁盘、内存和进程是否正常；
3. **最小导入**：区分 Python 包问题与项目问题；
4. **直接构造环境**：区分 MuJoCo/DMControl 与项目 wrapper；
5. **完整 traceback**：不根据最外层统一报错猜测；
6. **最小运行**：先关闭视频、W&B 和 compile；
7. **退出码与产物**：日志看似正常不等于成功；
8. **保存现场**：记录命令、commit、依赖、硬件和解决方案。
