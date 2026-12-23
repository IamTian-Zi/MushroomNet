# MushroomNet 1.0.0rc2 发布验证

[许可证](../../LICENSE) · [包内回归记录](matrix.json) · [发行包 SHA-256](SHA256SUMS.txt) · [发布步骤](../../docs/RELEASE.md)

## 本地验收

从 [Apache 官方原文](https://www.apache.org/licenses/LICENSE-2.0.txt)取得许可证。逐个核对 1 个 sdist 和 10 个 wheel 的 License-Expression、License-File、许可证原文字节、运行时资源和依赖声明。全部通过 Twine 严格检查。源码包根目录包含 LICENSE，wheel 的许可证位于对应的 .dist-info/licenses/LICENSE。

| 系统 | CPython | 结果 |
|---|---|---|
| Windows x64 | 3.10.21、3.11.16、3.12.14、3.13.15、3.14.8 | 5 个独立环境分别通过 pip check、安装示例和 131 项测试 |
| WSL2 Ubuntu 20.04 x86_64 | 3.10.21、3.11.16、3.12.14、3.13.15、3.14.7 | 5 个 manylinux_2_31_x86_64 wheel 分别通过相同检查 |

这 10 组最小依赖环境各跳过 1 项可选 PyTorch 测试。另将开发环境从 rc1 升级到 rc2，320 项通过，49 项 CUDA 用例跳过。测试范围重叠，不合计为独立用例。

验证两个本地体验 ZIP 中的 10 个 wheel 与候选目录字节一致，Colab 笔记本内嵌同一份 Linux ZIP。Windows 3.14 和 Linux 3.12 的 ZIP 独立安装与使用检查均通过。Windows 的[归巢演示](https://iamtian-zi.github.io/MushroomNet/results/1.0.0rc2/homing/report.html)通过，学习 192 帧后 24/24 到达，空白模型 0/24。rc2 未在 Colab 上重新计时。

## 测试索引

[TestPyPI 1.0.0rc2](https://test.pypi.org/project/mushroomnet/1.0.0rc2/) 已发布，正式 PyPI 未发布。远端 10 个 wheel 和 1 个源码包的文件名和 SHA-256 与本地清单完全一致。项目页展示 Apache License 2.0。

- [Windows CPython 3.14.8](testpypi-Windows-3.14.8.json) 直接从 TestPyPI 下载，禁用 MushroomNet 的本地缓存并使用哈希校验。
- [Linux CPython 3.12.14](testpypi-Linux-3.12.14.json) 在 WSL 直连测试站时 TLS 握手超时。改用 Windows pip 从 TestPyPI 下载 CPython 3.12 Linux wheel，核对哈希后在 WSL 的全新环境离线安装。
- 两者使用 NumPy 2.5.5，通过 pip check、独立导入、三种记忆训练、批量与图像预测、保存重载、继续写入及遗忘。没有安装 PyTorch。
- 比较[测试站下载的 Linux wheel](testpypi-Linux-trials.csv)和[本地 Windows 候选包](homing/trials.csv)的全部 48 条试验，训练标志、起点、方向、到达判定及步数逐条相同。仅一行最终距离相差 3.89 × 10⁻¹⁶。训练组 24/24 到达，空白组 0/24。
