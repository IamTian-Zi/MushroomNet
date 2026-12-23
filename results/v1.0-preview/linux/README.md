# Linux 与 Colab 体验包验收

[安装步骤](../../../tools/trial/LINUX.txt) · [运行记录](matrix.json) · [各 wheel 校验值](SHA256SUMS.txt) · [ZIP 与笔记本校验值](TRIAL_SHA256SUMS.txt)

## Linux 本地验证

以 1.0.0rc1 的原始源码包为输入，在 WSL2 Ubuntu 20.04 x86_64 使用 GCC 9.4 编译。auditwheel 6.8.2 检查、修复标签后，五个安装包都要求 glibc 2.31 或更新版本。每个环境都直接安装 `MushroomNet-1.0.0rc1-linux-x86_64.zip`，依赖由本地 wheel 缓存提供。每组均通过 pip check 和独立使用示例，未安装 PyTorch。

| CPython | NumPy | 包内回归 | 依赖审查 |
|---|---|---|---|
| 3.10.21 | 2.2.6 | 131 通过，1 跳过 | [cp310](cp310-audit.txt) |
| 3.11.16 | 2.4.6 | 131 通过，1 跳过 | [cp311](cp311-audit.txt) |
| 3.12.14 | 2.5.5 | 131 通过，1 跳过 | [cp312](cp312-audit.txt) |
| 3.13.15 | 2.5.5 | 131 通过，1 跳过 | [cp313](cp313-audit.txt) |
| 3.14.7 | 2.5.5 | 131 通过，1 跳过 | [cp314](cp314-audit.txt) |

每组跳过项为可选的 PyTorch 接口检查。另在本地执行了 [17 项安装器测试](../../../tests/test_trial.py)，覆盖平台、解释器、校验失败等分支。未测试 ARM、musl、自由线程解释器或 GPU。

## Google Colab 实测

使用浏览器在 Colab 上传 rc1 的自包含笔记本并运行全部单元格，记录见 [matrix.json](matrix.json)。当前版本可直接使用[公开入门笔记本](../../../examples/MushroomNet.ipynb)。

- 实测 Linux x86_64、glibc 2.39、Python 3.13.18、NumPy 2.4.6、PyTorch 2.14.1+cpu。云端打印的 ZIP SHA-256 与本地 ZIP 一致，还逐字节检查了笔记本内嵌数据。
- 二值、计数和衰减记忆均回忆出 `[0, 1, 0, 1]`。逐条和批量读出、图像批处理、存档重载、继续写入及 PyTorch Dataset 与 MushroomLayer 读出均通过断言。这是接口和训练样本回忆检查。
- 自适应 K 学习 192 帧，平均 K 为 32.03。训练后 24/24 归巢，耗时 31～92 步。未训练对照组 0/24，均达到 220 步上限。最后输出 `MUSHROOMNET_COLAB_PASS`。

## 维护者复现

在每个目标解释器下用 `python -m pip wheel --no-deps -w raw <源码包路径>` 构建，在装有 auditwheel 和 patchelf 的 Linux 环境中对每个原始 wheel 执行 `auditwheel show` 和 `auditwheel repair`。将审核过的五个 wheel 和原始源码包放入独立目录 `dist/1.0.0rc1-linux`。检查无误后在项目根目录运行以下命令。更新安装包需同步重建、重测笔记本。

```sh
python -m twine check --strict dist/1.0.0rc1-linux/*
python tools/check_release.py dist/1.0.0rc1-linux 1.0.0rc1 > results/v1.0-preview/linux/SHA256SUMS.txt
python tools/build_trial.py --linux
python tools/colab_trial.py
python -m pytest -q tests/test_trial.py
```
