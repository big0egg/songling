# Conda 环境文件

[安装与环境检查](../README.md) · [项目运行](../introduce.md)

两份 YAML 分别指定 CUDA 和 ROCm 后端。`requirements-v01.txt` 由两端共用，`constraints-cuda.txt` 仅用于 NVIDIA 笔记本。

## E10 本地逆解

从仓库根目录运行。已有 `.venv-piper-ik` 时只需激活。首次安装使用下面的命令，复用 `lerobot-cuda` 的 PyTorch、CUDA 和 PiPER SDK。Placo 及兼容的 NumPy 只装到项目虚拟环境。

```bash
conda activate lerobot-cuda
python -m venv --system-site-packages .venv-piper-ik
source .venv-piper-ik/bin/activate
python -m pip install --only-binary=:all: -r environments/requirements-piper-ik.txt
python -m pip install --no-index --no-deps --no-build-isolation --ignore-installed -e ./lerobot-main
command -v lerobot-rollout
python -c 'import placo, torch, numpy; print(placo.__file__, torch.cuda.is_available(), numpy.__version__)'
```

确认入口指向 `.venv-piper-ik/bin/lerobot-rollout`。运行 `deactivate` 返回原环境。移动仓库后需重建虚拟环境。

离线测试用 `python -m pytest -q tests/test_piper_e10.py tests/test_piper_follower.py`。本机有抓取放置 E10 权重和验证集第 2 轮时，可用 `python -m pytest -q -s tests/test_piper_e10_archive.py` 测试两组 EMA 的 CUDA 推理。测试对归档里最长的连续可训练片段按 10 Hz 只预测，临时转换目录由 pytest 管理。结果中的 `valid` 只说明该候选通过软件检查。
