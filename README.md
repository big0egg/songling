# Songling · PiPER × LeRobot × FlowDP3 环境配置

录制和回读见 [introduce.md](introduce.md)。已配置训练机的短训练、W&B 和断点恢复见[训练说明](introduce.md#2-训练)。现有笔记本可直接跳到[激活与环境验收](#check)。

**本机已验证的训练环境**　Ubuntu 22.04、RX 7700 XT、Python 3.12、PyTorch 2.9.1+rocm6.4、torchvision 0.24.1+rocm6.4，项目内环境为 `.venv-rocm`。如需重建，在独立 Python 3.12 环境安装上述后端及配套 Triton 后，使用以下命令。回放和导出需要 PiPER SDK 和 python-can，无需连接硬件。

```bash
uv pip install --python .venv-rocm/bin/python -r environments/requirements-flowdp3.txt -e './lerobot-main[dataset,hardware]' 'torch==2.9.1+rocm6.4' 'torchvision==0.24.1+rocm6.4'
```

下表中的 Ubuntu 24.04 / ROCm 7.1.1 方案仍为备选配置。

## 1. 选择环境

| 项目 | NVIDIA 笔记本 | AMD 训练机 |
|---|---|---|
| 状态 | 本机已验证 | Conda 依赖解析通过，待实机验证 |
| 系统 | Ubuntu 24.04.4，x86_64 | 此安装方案面向 Ubuntu 24.04，x86_64 |
| GPU | RTX 4060 Laptop，8188 MiB，驱动 580.159.03 | RX 7700 系列 12 GB，实际型号、驱动待核对 |
| Conda 环境 | [lerobot-cuda](environments/lerobot-cuda.yml) | [lerobot-rocm](environments/lerobot-rocm.yml) |
| Python | 3.12.16 | 3.12 |
| PyTorch / torchvision | 2.9.1 + cu128 / 0.24.1 | 2.9.1 + ROCm 7.1.1 / 0.24.0 |

两台电脑使用同一份本地 LeRobot 0.7.2 源码和[通用依赖](environments/requirements-v01.txt)。Conda 管理 Python，环境内的 `python -m pip` 安装依赖，无需 uv。两个 YAML 都设置了 `PYTHONNOUSERSITE=1`，防止用户目录中的其他 Python 包混入。V0.1 不需要 PiPER 或 RealSense SDK。

## 2. 首次安装

在仓库根目录打开终端。首次安装需要网络，只执行对应机器的小节。先运行 `conda env list` 检查环境是否已经存在。

### 2.1 NVIDIA 笔记本

先用 `nvidia-smi` 确认驱动能识别显卡。YAML 使用 Anaconda 官方源和 [PyTorch CUDA 12.8 构建](https://pytorch.org/get-started/previous-versions/)。再按[本机约束](environments/constraints-cuda.txt)安装项目依赖。该文件仅用于 CUDA 环境。

```bash
conda env create -f environments/lerobot-cuda.yml
conda activate lerobot-cuda
python -m pip install -c environments/constraints-cuda.txt -r environments/requirements-v01.txt -e './lerobot-main[dataset,hardware]'
```

**V0.2～V0.3 采集笔记本追加依赖**　PiPER SDK 采用已验证 V3 解码的预发布版 0.7.0a1。CAN 日志回放、标定采样回读和真机录制使用同一份依赖。只做 V0.1 模拟或 AMD 训练可跳过。现场监听还用到 Ubuntu 的 `iproute2`、`can-utils` 和 `coreutils`，录制界面需要本地图形桌面和 Tk。

```bash
conda activate lerobot-cuda
python -m pip install -c environments/constraints-cuda.txt -r environments/requirements-v02.txt
python -m pip check
python -c 'import tkinter, cv2, can, piper_sdk, pyrealsense2, pyarrow; from PIL import ImageTk'
command -v ip candump timeout stdbuf
```

### 2.2 AMD 训练机

**此配置尚未在训练机上实测。** 先运行 `cat /etc/os-release`、`uname -r`、`rocminfo` 和 `rocm-smi`，核对显卡完整型号、系统、驱动和 GPU 可见性。参照 [AMD Radeon 支持矩阵](https://rocm.docs.amd.com/projects/radeon-ryzen/en/docs-7.1.1/docs/compatibility/compatibilityrad/native_linux/native_linux_compatibility.html)。

YAML 使用 [AMD 为 Ubuntu 24.04 提供的 Python 3.12 包](https://rocm.docs.amd.com/projects/radeon-ryzen/en/docs-7.1.1/docs/install/installrad/native_linux/install-pytorch.html)，仅适用于匹配的 Linux x86_64 环境。若机器仍是 Ubuntu 22.04，先参考[实施手册第 2 节](PIPER_FLOWDP3_PLAN.md#env)核对兼容方案。不要直接安装该页面 Ubuntu 22.04 示例中的 cp310 包。Conda 不会替换宿主机 GPU 驱动。

确认主机条件匹配后运行以下命令。安装项目时锁住已安装的 ROCm 包，以免 pip 解析依赖时切换后端。

```bash
conda env create -f environments/lerobot-rocm.yml
conda activate lerobot-rocm
python -m pip list --format=freeze | grep -E '^(torch|torchvision|triton)==' > "$CONDA_PREFIX/backend-constraints.txt"
python -m pip install -c "$CONDA_PREFIX/backend-constraints.txt" -r environments/requirements-v01.txt -e './lerobot-main[dataset,hardware]'
```

<a id="check"></a>

## 3. 激活与环境验收

每次打开终端，在仓库根目录激活对应环境。笔记本执行

```bash
conda activate lerobot-cuda
python -m pip check
python scripts/check_backend.py --backend cuda
```

训练机执行

```bash
conda activate lerobot-rocm
python -m pip check
python scripts/check_backend.py --backend rocm
```

`pip check` 应显示 `No broken requirements found.`。使用 uv 创建的环境可运行 `uv pip check --python .venv-rocm/bin/python`。[后端检查](scripts/check_backend.py)默认使用小宽度 U-Net 和 2048 点合成观测，覆盖 A/B/C/D 与 J7/E10，检查完整策略损失、反向传播、AdamW 更新、EMA 回读和固定噪声动作预测。通过时显示 `PASS  cuda` 或 `PASS  rocm`。使用结束后运行 `conda deactivate`。

如需测正式宽度和批量，在已激活的 ROCm 环境运行 `python scripts/check_backend.py --backend rocm --full-size --batch-size 80`。可追加 `--groups A B C --action-key action_joint` 选择子集。该测试仅执行一次参数更新，报告 PyTorch 分配显存峰值，持续训练还需考虑后续更新的优化器状态。真实示教的批量训练和结果汇总见[四组点云消融](introduce.md#四组点云消融)。

## 4. 常见环境问题

- **找不到项目模块**　用 `python -c "import sys, lerobot; print(sys.executable, lerobot.__file__)"` 核对解释器属于所选 Conda 环境，源码来自当前仓库的 `lerobot-main/src`。若路径错误，进入仓库根目录重新执行对应的本地安装命令。
- **显卡检查失败**　先确认系统能识别设备，再用 `python scripts/check_backend.py --backend cpu` 单独检查 CPU 依赖。CPU 通过后仍需验证对应 GPU。
- **用户级包冲突**　激活环境后检查 `echo "$PYTHONNOUSERSITE"`，预期值为 `1`。若刚修改过环境变量，请重新激活环境。
