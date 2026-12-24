# MushroomNet 1.4.0 发布清单

[PyPI 1.4.0](https://pypi.org/project/mushroomnet/1.4.0/) · [发行验证](../results/1.4.0/README.md) · [分类与校准](../results/v1.4/README.md) · [SHA-256 清单](../results/1.4.0/SHA256SUMS.txt)

运行 `python -m pip install -U mushroomnet` 升级。正式站的 10 个 wheel 和源码包均与本地清单一致。支持标准 CPython 3.10～3.14 的 Windows x64 和 Linux x86-64（glibc ≥ 2.31）。在 1.4.0 仍为默认版本时，可运行 `python -I tools/verify_pypi_install.py 1.4.0` 复测无版本约束安装。

## 历史记录 · 1.1.0

[PyPI 1.1.0](https://pypi.org/project/mushroomnet/1.1.0/) · [发行验证](../results/1.1.0/README.md) · [CPU 对比实验](../results/v1.1/README.md) · [SHA-256 清单](../results/1.1.0/SHA256SUMS.txt)

本版从同一个源码包构建 Windows x64 和 Linux x86-64（glibc ≥ 2.31）标准 CPython 3.10～3.14 的 10 个 wheel。每个 wheel 在独立环境通过依赖检查、冒烟测试和 148 项包内测试，跳过 1 项。全部 11 个文件通过元数据、许可证、包内容及 Twine 严格检查，正式站文件与本地摘要逐个一致。

使用 `python -m pip install -U mushroomnet` 升级。仍为默认版本时，运行 `python -I tools/verify_pypi_install.py 1.1.0` 验证全新环境无版本约束安装。以后可通过 `python tools/verify_testpypi.py 1.1.0 --production` 复验固定版本。

## 历史记录 · 1.0.0

[1.0.0 已发布至正式 PyPI](https://pypi.org/project/mushroomnet/1.0.0/)。[CPU 实测](../results/1.0.0/README.md)覆盖模型内存、单张预测和留出准确率。安装包目录为 `dist/pypi-1.0.0`。发布以正式站文件与本地 SHA-256 清单的一致性为准。

### 复验 1.0.0 安装

[线上安装测试](https://github.com/IamTian-Zi/MushroomNet/actions/runs/51330748803)已覆盖 Ubuntu 和 Windows。若 PyPI 最新版本仍为 1.0.0，可在本仓库中运行以下命令复现。

```sh
python -I tools/verify_pypi_install.py 1.0.0
```

这里的版本号用于检查结果。脚本在临时虚拟环境实际执行 `pip install mushroomnet`，不固定安装版本，关闭缓存和用户 pip 配置，并检查正式站来源、校验值、NumPy 自动安装、示例和归巢记录。发布新版本以后，旧版的固定版本复验可用 `python tools/verify_testpypi.py 1.0.0 --production`。

## 1.0.0 构建与上传记录

本版已完成上传。以下命令仅供后续版本参考，发布新版本时应替换版本号和目录。

在新的空目录中构建版本 1.0.0，依次检查源码包和 Windows x64、Linux x86-64 的 CPython 3.10～3.14 wheel。每个 wheel 单独在干净环境安装，运行 pip check、tools/smoke.py 和包内测试。构建方法见下方候选版记录，替换为本版路径和版本号。正式站和 TestPyPI 令牌相互独立。首次创建项目时，在终端提示符中输入正式 PyPI 令牌。

```powershell
.\build\release-tools\Scripts\python.exe -m keyring set https://upload.pypi.org/legacy/ __token__
```

发布前核对目录仅有清单中的 11 个文件。首次发布成功即可把账号级令牌替换为项目专用令牌，并撤销旧令牌。已发布的版本不能覆盖，修订需使用新版本号。

```powershell
python -m twine check --strict "dist/pypi-1.0.0/*"
python tools/check_release.py dist/pypi-1.0.0 1.0.0
python -m twine upload --non-interactive --repository-url https://upload.pypi.org/legacy/ --username __token__ "dist/pypi-1.0.0/*"
python tools/verify_testpypi.py 1.0.0 --production
```

## 历史记录 · TestPyPI 1.0.0rc2

候选版本为 `1.0.0rc2`。本机的 `dist/pypi-1.0.0rc2` 只放本版发行物，校验清单保存在 [SHA256SUMS.txt](../results/1.0.0rc2/SHA256SUMS.txt)。[验证记录](../results/1.0.0rc2/README.md)区分本机通过的环境和未执行的平台。已发布至 [TestPyPI](https://test.pypi.org/project/mushroomnet/1.0.0rc2/)，rc2 仅用于测试。

开源准备阶段补充的署名和英文示例只影响后续构建。此处校验清单对应已上传的 rc2 文件。禁止把本地重建的同版本文件混入原始发行目录。

## 复现构建

在源码仓库根目录操作。使用标准 CPython 3.10～3.14 和 C++17 编译器。下面的命令使用已经激活的构建虚拟环境，另选空目录以免混入历史 wheel。Windows 使用 MSVC 开发终端，或按 [中文 README](../README.zh-CN.md) 指定 MinGW 与 Ninja。Linux 若默认编译器不可用，可以设置 `export CXX=/usr/bin/g++`。构建工具通过 pip 隔离安装。

```sh
python -m pip install build twine
python -m build --sdist --outdir candidate
python -m pip wheel --no-deps --no-cache-dir --wheel-dir candidate candidate/mushroomnet-1.0.0rc2.tar.gz
python -m twine check --strict candidate/*
python tools/check_release.py candidate 1.0.0rc2
```

最后一条命令比对元数据、可选依赖、Python 和 CUDA 资源、原生扩展及源码包内容，成功后打印 SHA-256。在每个目标 Python 解释器下复用同一个源码包执行 wheel 构建。Windows 本地常规 wheel 只用于对应的 CPython 主次版本和架构。Linux x86_64 版本用 auditwheel 检查并生成 manylinux_2_31_x86_64 wheel，发布目录只放经检查的版本。

## 干净环境验收

创建全新虚拟环境并激活，在项目根目录执行以下命令。对每个解释器重新创建环境。首次测试时不要预装 torch，先跑最小依赖检查，再装 pytest。也要换一个新环境把首条命令改成 `python -m pip install --no-cache-dir candidate/mushroomnet-1.0.0rc2.tar.gz`，验证源码安装。

```sh
python -m pip install --only-binary=mushroomnet --find-links candidate "mushroomnet==1.0.0rc2"
python -m pip check
python -I tools/smoke.py 1.0.0rc2
python -m pip install pytest
python -I -m pytest -q tests/test_api.py tests/test_batch.py tests/test_memory_rules.py tests/test_adaptive_k.py tests/test_checkpoint.py tests/test_public_api.py
```

最低限制使用 Python 3.10，并在安装命令中追加 `numpy==1.23.0`。该最低组合在 Windows pytest 捕获输出时遇到过 NumPy OpenBLAS DLL 初始化失败，见[复测详情](../results/1.0.0rc2/README.md)。同时用 `pytest -s` 和默认捕获模式复验并保留失败记录。另在有 PyTorch 的开发环境运行 `python -m pytest -q -rs`，再用 `cmake -S . -B build/native`、`cmake --build build/native --config Release` 和 `ctest --test-dir build/native -C Release --output-on-failure` 验证 C++。比较两种归巢模式与历史基线。若更改公开接口，应审核历史快照差异并添加迁移测试，保留原始 0.9.5 样本。

[手动 CI 工作流](../.github/workflows/preview.yml)从同一源码包构建 Windows、Linux、macOS 各自原生架构的 wheel，使用 [cibuildwheel 的隔离测试](https://cibuildwheel.pypa.io/en/stable/options/#test-command)运行示例及源码包内测试。它仅生成 CI 构件，没有发布步骤或 PyPI 写权限。正式版要复查 runner 架构、编译器和平台覆盖情况，并在 Linux CUDA 上复跑可选后端用例。

## 在 Windows 配置 TestPyPI

仅在本机 PowerShell 里运行以下命令。在提示符中输入 TestPyPI 创建的完整令牌，含 `pypi-` 前缀。输入默认不显示。此命令使用 Windows 用户的凭据管理器，Twine 按指定服务地址和用户名查找令牌。不要把令牌写入命令、仓库、截图或聊天记录。

```powershell
.\build\release-tools\Scripts\python.exe -m keyring set https://test.pypi.org/legacy/ __token__
```

确认候选目录仅有经过核验的 10 个 wheel 和 1 个源码包。rc2 已上传，不要重复上传。下列第一条是本次公开上传到 TestPyPI 的命令，第二条检查测试站的文件摘要并从该站安装到临时环境。NumPy 从正式索引单独安装。验证程序不会读取上传令牌。

```powershell
.\build\release-tools\Scripts\python.exe -m twine upload --non-interactive --repository-url https://test.pypi.org/legacy/ --username __token__ "dist/pypi-1.0.0rc2/*"
.\build\release-tools\Scripts\python.exe tools/verify_testpypi.py 1.0.0rc2
```

首次发布后可在 TestPyPI 将账号级令牌换成项目专用令牌，并撤销旧令牌。若不再需要保存本机凭据，运行 `python -m keyring del https://test.pypi.org/legacy/ __token__`，其中 python 为配置时使用的解释器。删除本机记录不会在测试站撤销令牌。见 [Twine 凭据说明](https://twine.readthedocs.io/en/stable/#keyring-support)和 [TestPyPI 使用指南](https://packaging.python.org/en/latest/guides/using-testpypi/)。

## 发布前由维护者确认

- 确认分发授权、许可证、维护者、公开仓库和问题反馈链接。项目已采用 [Apache-2.0](../LICENSE)，复查包含的第三方代码及依赖许可。
- 确认 PyPI 项目名和管理账户。查询不到现有版本不等于已获得名称。为正式仓库配置受保护的发布环境，可采用 [PyPI Trusted Publishing](https://docs.pypi.org/trusted-publishers/)。不要把令牌写进源码、笔记本或日志。
- 在授权后按 [PyPA 发布指南](https://packaging.python.org/en/latest/tutorials/packaging-projects/)先上传 TestPyPI。先从正式索引安装 numpy，再用 `python -m pip install --index-url https://test.pypi.org/simple/ --no-deps "mushroomnet==1.0.0rc2"` 单独验证测试索引的包。检查摘要、下载哈希和示例。
- 候选版如有变更应递增 rc 编号并重新构建。决定正式发布时，将 pyproject.toml 改为 1.0.0，同步 CMake 数字版本、包说明、归巢报告及发布文档，重跑全流程。仅上传审核通过的该版本 sdist 和 wheel。保留签名、校验清单及测试记录，不要把旧版 dist 目录整体上传。
- 发布后从 PyPI 创建新环境复验。候选版可按确切版本号安装，正式版通过 `python -m pip install mushroomnet` 安装，参见 [pip 预发布版说明](https://pip.pypa.io/en/stable/cli/pip_install/#pre-release-versions)。
