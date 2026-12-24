# Songling · PiPER × LeRobot × FlowDP3 环境配置

**按所在机器选一行。** 首次部署或重新克隆仓库后，先检查环境是否存在。已有环境可直接验收，日常操作见 [introduce.md](introduce.md)。

<a id="check"></a>

| 机器与用途 | Python 环境 | 首次安装 | 环境验收 | 日常操作 |
|---|---|---|---|---|
| AMD 训练机 · 离线导出、训练、评估 | uv 管理的 `.venv-rocm` | [安装 ROCm 环境](#rocm) | [检查 ROCm](#check-rocm) | [接收数据并训练](introduce.md#training) |
| NVIDIA 笔记本 · 录制、回读、推理 | Conda 环境 `lerobot-cuda` | [安装 CUDA 环境](#cuda) | [检查 CUDA](#check-cuda) | [录制](introduce.md#v03) · [推理](introduce.md#inference) · [回放](visual/README.md) |

两台机器使用同一版仓库代码和本地 [LeRobot 0.7.2](lerobot-main/pyproject.toml)。下文使用两台机器各自的仓库路径。若克隆位置不同，调整 `cd` 命令即可。`.venv-rocm/`、`data/` 和 `outputs/` 都由 [Git 忽略](.gitignore)，环境、示教数据和权重需分别准备。

<a id="rocm"></a>

## 1. AMD 训练机 · uv + ROCm 6.4

项目在 Ubuntu 22.04、RX 7700 XT 上验证过 Python 3.12、PyTorch 2.9.1+rocm6.4 和 torchvision 0.24.1+rocm6.4。新机器或新环境需重新验收。训练和导出无需连接相机、机械臂或 CAN 接口。

### 首次安装

在独立训练终端确认 [uv](https://docs.astral.sh/uv/getting-started/installation/) 可用，且 ROCm 能识别显卡。若终端自动进入 Conda 环境，先运行 `conda deactivate` 退出。以下步骤只安装 Python 环境，宿主机需已配置好 AMD 驱动和 ROCm。

```bash
cd /home/bigegg/songling
uv --version
rocminfo | grep -i 'Marketing Name'
rocm-smi
if [ -x .venv-rocm/bin/python ]; then
  .venv-rocm/bin/python --version
else
  echo "需要创建 .venv-rocm"
fi
```

如果已有 `.venv-rocm/bin/python`，跳到[激活与验收](#check-rocm)。首次创建时，使用 [uv 的 PyTorch 后端选项](https://docs.astral.sh/uv/guides/integration/pytorch/)安装 [ROCm 6.4 对应的构建](https://pytorch.org/get-started/previous-versions/)和配套 Triton。再从默认包源安装项目依赖，保留已选的 ROCm 版本。

```bash
# 独立训练终端中清除 ROS 等环境注入的 Python 和动态库路径
unset PYTHONPATH LD_LIBRARY_PATH
uv venv --python 3.12 .venv-rocm
uv pip install --python .venv-rocm/bin/python --torch-backend=rocm6.4 \
  'torch==2.9.1+rocm6.4' 'torchvision==0.24.1+rocm6.4' 'pytorch-triton-rocm==3.5.1'
uv pip install --python .venv-rocm/bin/python \
  -r environments/requirements-flowdp3.txt -e './lerobot-main[dataset,hardware]' \
  'torch==2.9.1+rocm6.4' 'torchvision==0.24.1+rocm6.4'
```

[训练依赖](environments/requirements-flowdp3.txt)已包含[通用依赖](environments/requirements-v01.txt)、回放 CAN 日志所需的 PiPER SDK 和 python-can，以及 W&B 和 Matplotlib。训练机无需安装 RealSense SDK。

<a id="check-rocm"></a>

### ROCm 激活与验收

```bash
cd /home/bigegg/songling
unset PYTHONPATH LD_LIBRARY_PATH
source .venv-rocm/bin/activate
uv pip check --python .venv-rocm/bin/python
python -c 'import can, piper_sdk, pyarrow, matplotlib, wandb'
python scripts/check_backend.py --backend rocm
```

依赖检查应无冲突，后端检查最后应显示 `PASS  rocm`。接下来按[训练说明](introduce.md#training)放置数据。退出 uv 虚拟环境用 `deactivate`。

> **备选配置**　[lerobot-rocm.yml](environments/lerobot-rocm.yml) 面向 Ubuntu 24.04 和 ROCm 7.1.1，仅通过 Conda 依赖解析，尚未实机验证。当前 Ubuntu 22.04 训练机只用上面的 uv 流程。评估备选方案前请核对 [AMD 支持矩阵](https://rocm.docs.amd.com/projects/radeon-ryzen/en/docs-7.1.1/docs/compatibility/compatibilityrad/native_linux/native_linux_compatibility.html)。

<a id="cuda"></a>

## 2. NVIDIA 笔记本 · Conda + CUDA 12.8

项目在 Ubuntu 24.04.4、RTX 4060 Laptop、驱动 580.159.03 上验证过 Python 3.12.16、PyTorch 2.9.1+cu128 和 torchvision 0.24.1+cu128。录制与推理需要本地图形桌面、Tk 和 RealSense SDK，CAN 检查还用到系统工具 `iproute2`、`can-utils` 和 `coreutils`。

### 首次安装

```bash
cd /home/mecx/songling
nvidia-smi
conda env list
```

如果已有 `lerobot-cuda`，跳到[激活与验收](#check-cuda)。首次创建时，[环境文件](environments/lerobot-cuda.yml)安装 Python 和 CUDA 版 PyTorch，并设置 `PYTHONNOUSERSITE=1`。随后使用 [CUDA 版本约束](environments/constraints-cuda.txt)安装本地源码、通用依赖和[采集依赖](environments/requirements-v02.txt)。PiPER SDK 使用已验证 V3 解码的 0.7.0a1。

```bash
conda env create -f environments/lerobot-cuda.yml
conda activate lerobot-cuda
python -m pip install -c environments/constraints-cuda.txt \
  -r environments/requirements-v01.txt -r environments/requirements-v02.txt \
  -e './lerobot-main[dataset,hardware]'
```

<a id="check-cuda"></a>

### CUDA 激活与验收

```bash
cd /home/mecx/songling
conda activate lerobot-cuda
python -m pip check
python -c 'import tkinter, cv2, can, piper_sdk, pyrealsense2, pyarrow; from PIL import ImageTk'
command -v ip candump timeout stdbuf
python scripts/check_backend.py --backend cuda
```

`pip check` 应显示 `No broken requirements found.`，四个系统工具应各输出一条路径，后端检查最后应显示 `PASS  cuda`。接下来按[录制说明](introduce.md#v03)或[推理说明](introduce.md#inference)操作。退出 Conda 环境用 `conda deactivate`。

## 3. 验收范围与排查

[后端检查](scripts/check_backend.py)使用小宽度 U-Net 和 2048 点合成观测，覆盖 A/B/C/D 与 J7/E10，检查损失、反向传播、AdamW 更新、EMA 回读和固定噪声动作预测。它不读取示教数据，也不操作硬件接口。

- **找不到模块**　运行 `python -c "import sys, lerobot; print(sys.executable, lerobot.__file__)"`。解释器应属于上表所选环境，源码应位于本仓库的 `lerobot-main/src/`。若源码路径错误，在仓库根目录重跑对应的本地安装命令。
- **后端不匹配**　核对检查脚本打印的 `torch`、`hip`、`cuda` 和 GPU 名称。AMD 构建应有 `hip` 版本号。训练脚本在两种 GPU 上都使用 `--device cuda`，验收脚本在 AMD 上使用 `--backend rocm`。
- **显卡检查失败**　先核对系统工具能否识别显卡，再用 `python scripts/check_backend.py --backend cpu` 单独检查 CPU 依赖。CPU 通过后仍需重新验收 GPU。
- **估算训练显存**　在已激活的 ROCm 环境运行 `python scripts/check_backend.py --backend rocm --full-size --batch-size 80`。可追加 `--groups A B C --action-key action_joint` 选择子集。每种组合仅更新一次，报告的显存峰值仅供参考。真实数据训练见[四组点云消融](introduce.md#四组点云消融)。
