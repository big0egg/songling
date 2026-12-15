# 两机环境

V0.1 在 Linux x86_64、Python 3.12、PyTorch 2.9.1 CPU 上验证。以下命令从仓库根目录运行。本地 `.venv` 已建好时直接激活即可。无需相机、CAN、外部策略仓库或模型下载。

## 重建 CPU 环境

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu --no-deps 'torch==2.9.1+cpu' 'torchvision==0.24.1+cpu'
python -m pip install -c environments/constraints-cpu.txt -e './lerobot-main[dataset,hardware]' torchcodec opencv-python-headless PyYAML pytest ruff
python -m pip check
python scripts/check_backend.py --backend cpu
HF_HUB_OFFLINE=1 python -m lerobot.scripts.piper_smoke_test
OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 python -m pytest -q tests
```

[CPU 约束文件](constraints-cpu.txt)只包含环境中的第三方包。LeRobot 始终从当前目录安装。若安装失败，先检查 Python 小版本与 CPU wheel 是否匹配。测试使用本地 Parquet 和无损图像，不需要编码视频。

## 笔记本与训练机

以下是待实机验证的环境步骤。分别使用新环境，保持项目代码版本一致。不要将 CPU 约束或笔记本的 CUDA 锁文件复制到 AMD 环境。

- 笔记本可在独立的 Python 3.12 环境选用手册中的 CUDA 组合。
- AMD 训练机先核实完整显卡型号、系统、驱动、ROCm 和 Python ABI，再按[手册第 2 节](../PIPER_FLOWDP3_PLAN.md#env)选择匹配的 PyTorch 和 torchvision。保留旧环境，不自动修改驱动。
- 两端装好各自的 PyTorch 后，在对应环境内执行以下命令。下面用 `sys.prefix` 将约束写入当前虚拟环境。

```bash
prefix=$(python -c 'import sys; print(sys.prefix)')
python -m pip freeze | grep -E '^(torch|torchvision|triton|pytorch-triton-rocm)==' > "$prefix/backend-constraints.txt"
python -m pip install -c "$prefix/backend-constraints.txt" -e './lerobot-main[dataset,hardware]' 'torchcodec==0.8.*' 'opencv-python-headless==4.11.0.86' PyYAML pytest
python -m pip check
```

笔记本运行 `python scripts/check_backend.py --backend cuda`，AMD 主机运行 `python scripts/check_backend.py --backend rocm`。指定后端不可用时脚本会失败。检查覆盖 D 组编码器、梯度、Conv1d、AdamW 更新及内存权重回读。所有张量随机生成，不产生策略动作。请同时运行上面的 CPU 数据测试。V0.1 尚未实现完整策略训练，后续会单独验证训练依赖、显存峰值和跨机模型一致性。
