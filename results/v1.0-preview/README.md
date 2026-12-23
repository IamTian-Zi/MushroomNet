# MushroomNet 1.0.0rc1 验证记录

[机器可读记录](matrix.json) · [SHA-256](SHA256SUMS.txt) · [安装和迁移](../../docs/API.md) · [发布清单](../../docs/RELEASE.md)

## 从发行物安装

所有 Windows wheel 都由同一个源码包构建。各组使用全新的虚拟环境，从本地缓存的依赖包离线安装，先执行 `pip check` 和 `python -I` 示例，再安装 pytest 并运行源码包随附的测试。示例在项目外执行，验证导入路径在虚拟环境中。Windows 在运行时仅保留虚拟环境和系统 PATH，不依赖开发环境的 MinGW 路径。Linux 采用 WSL2 Ubuntu 20.04，显式指定 GCC 9.4。这里的干净环境指 Python 依赖隔离，系统组件仍由宿主机提供。

| 系统 | CPython | NumPy | 安装来源 | 依赖与示例 | 包内测试 |
|---|---|---|---|---|---|
| Windows AMD64 | 3.10.21 | 1.23.0 | wheel | 通过 | 131 通过，1 跳过 |
| Windows AMD64 | 3.10.21 | 2.2.6 | wheel | 通过 | 131 通过，1 跳过 |
| Windows AMD64 | 3.11.16 | 2.4.6 | wheel | 通过 | 131 通过，1 跳过 |
| Windows AMD64 | 3.12.14 | 2.5.5 | wheel | 通过 | 131 通过，1 跳过 |
| Windows AMD64 | 3.13.15 | 2.5.5 | wheel | 通过 | 131 通过，1 跳过 |
| Windows AMD64 | 3.14.8 | 2.5.5 | wheel | 通过 | 131 通过，1 跳过 |
| Windows AMD64 | 3.14.8 | 2.5.5 | sdist | 通过 | 131 通过，1 跳过 |
| Linux x86_64 | 3.12.14 | 2.5.5 | sdist | 通过 | 131 通过，1 跳过 |

每组均未安装 PyTorch，唯一跳过的是可选的 MushroomLayer 接口检查。[独立安装检查](../../tools/smoke.py)覆盖默认设置、三种记忆、Trainer、批量与逐条读出、图像输入、中文路径存储、重载与继续更新、选择性遗忘、缺失可选依赖时的提示和运行时资源。训练样本回忆输出为 `[0, 1, 0, 1]`，不能据此推算新数据准确率。

**最低版本的已知现象**　Windows 3.10.21 + NumPy 1.23.0 首次安装、pip check 和模型示例通过，首次 pytest 收集用例时加载 NumPy 自带 OpenBLAS DLL 报 WinError 1114。仅导入 NumPy、不导入 MushroomNet 的独立 pytest 文件也能间歇复现。另建虚拟环境后用 `pytest -s` 通过，默认捕获模式连续两轮通过，但重定向日志后另一次收集又失败。表中该行记录复测结果。尚未查明 DLL 初始化失败的根因，Windows 新环境优先使用 pip 自动选择的兼容新版 NumPy。

## 升级与完整回归

- 从已安装的 0.9.5 提取公开签名和三份真实模型存档。1.0.0rc1 核对恢复后的分数和存档字节，按相同顺序继续学习、解除巩固、遗忘，再次比对预测及存档。binary、count、decay 全部一致。见[旧版样本](../../tests/compat)和[兼容测试](../../tests/test_public_api.py)。
- Windows x64 开发虚拟环境由 0.9.5 升级到本版 wheel，CPython 3.14.8、PyTorch 2.16.0+cpu 下全量 303 项通过，49 项因 CUDA 环境不足跳过。另运行 PyPI 包说明与 API 指南的全部五段代码，均通过。CPU 完整测试与上述干净安装测试有重叠，不能累加为独立用例数。
- 解压正式候选源码包后单独用 CMake Debug 构建，CTest 1/1 通过。
- [自适应](https://iamtian-zi.github.io/MushroomNet/results/v1.0-preview/adaptive/report.html)和[固定激活](https://iamtian-zi.github.io/MushroomNet/results/v1.0-preview/fixed/report.html)训练后均为 24/24 归巢，空白模型均为 0/24。两个模式各自的 frames.csv、trials.csv 与 v0.9.5 逐字节相同。
- 五个 Windows x64 wheel 大小为 300,741～314,228 字节，sdist 为 55,231 字节，不含独立安装的 NumPy。全部通过 Twine 严格检查和[包内容校验](../../tools/check_release.py)。体积为压缩包大小，不能用来估算模型运行内存。

## 范围

后续已补测 [Linux manylinux 体验包和 Colab CPU](linux/README.md)，另有 5 组独立的 Linux ZIP 安装。未实测 macOS、ARM、自由线程 CPython 和本版 CUDA。未运行远端 CI，也未上传到 TestPyPI 或 PyPI。当前仅在本地提供候选包。
