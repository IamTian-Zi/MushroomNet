# MushroomNet

[项目主页](https://iamtian-zi.github.io/MushroomNet/) · [English](README.md) · [中文 API](docs/API.md) · [英文 API](docs/API.en.md) · [在 Colab 体验](https://colab.research.google.com/github/IamTian-Zi/MushroomNet/blob/main/examples/MushroomNet.ipynb)

**[v1.4.0 正式版](https://github.com/IamTian-Zi/MushroomNet/releases/tag/v1.4.0)** · [PyPI](https://pypi.org/project/mushroomnet/1.4.0/) · [安装验证与校验值](results/1.4.0/README.md) · [分类测试](results/v1.4/README.md)

```sh
python -m pip install -U mushroomnet
```

## 增量学习、批量分类与陌生输入拒识

MushroomNet 可以在 CPU 上逐条学习带标签的样本，无需反向传播。v1.4 新增 `partial_fit` 追加训练、独立验证集阈值校准和批量决策。基础安装只依赖 NumPy，PyTorch 与 OpenCV 按需安装。

下面的[可运行示例](examples/classification.py)用类别 0～2 训练，用 3、4 提供陌生验证样本。类别 5 在最后一批预测时才出现。

```python
import numpy as np
import mushroomnet as mn

rng = np.random.default_rng(42)
def sample(labels):
    return np.eye(6)[labels] + rng.normal(0, 0.22, (len(labels), 6))

model = mn.MushroomBody(6, kc_dim=512, fan_in=3, top_k=16,
                        output_dim=3, learning_rule="count")
y = np.tile([0, 1, 2], 30)
model.fit(sample(y), y)
model.partial_fit(sample(y[:6]), y[:6])

report = model.calibrate(sample(y), y, unknown_data=sample([3, 4] * 50),
                         target_fpr=0.01)
print(model.score(sample(y), y))
batch = sample([0, 1, 2, 5])
print(model.predict_labels(batch).tolist())  # [0, 1, 2, None]
print([d.reason for d in model.decide_batch(batch)])
```

返回 `None` 表示模型拒识。`score` 把拒识计为未命中。要按最高分强制分类，可以给 `score` 或 `predict_labels` 传入 `reject=False`。原有 `predict` 和 `predict_batch` 仍返回分数。校准只更新阈值，也可设 `apply=False` 预览结果。

### 校准能改变什么

在 Digits 上用数字 0～7 训练，把 8 和 9 的样本分开用于校准和测试。下表汇总了**计数记忆**在三次划分中的结果。正确接受率和拒识率以全部熟悉测试样本为分母，误报率以陌生测试样本为分母。

| 拒识策略 | 熟悉样本正确接受率 | 熟悉样本拒识率 | 陌生样本误报率 |
|---|---:|---:|---:|
| 原默认阈值 | 26.41% | 73.59% | 0.19% |
| 校准目标 1% | 52.25% | 47.64% | 1.13% |
| 校准目标 5% | 71.86% | 27.68% | 8.10% |

强制分类准确率始终为 **93.31%**。目标仅约束校准集，独立测试中的误报率可能更高。参见[三种记忆的对照结果](results/v1.4/README.md)和[复现实验](benchmarks/classification_v14.py)。

从 1.1 升级还可使用 [CPU 批量优化](results/v1.1.2/README.md)、[帧流处理](results/v1.2/README.md)、[关键帧选择](results/v1.3/README.md)、[衰减时钟](results/v1.3.1/README.md)与[双层记忆](results/v1.3.2/README.md)。用法见[中文 API 指南](docs/API.md)。

## 记忆原理

作者及维护者为 [IamTian-Zi](https://github.com/IamTian-Zi)。可在 [GitHub Issues](https://github.com/IamTian-Zi/MushroomNet/issues) 反馈问题。

MushroomNet 按 [Apache License 2.0](LICENSE) 发布。从 1.0.0rc2 起，源码发行包和每个 wheel 均附许可证原文。

MushroomNet 用固定稀疏投影把一帧特征编码为 K 个活跃肯扬细胞（KC），再按标签写入二值、计数或指数衰减记忆。[C++17 核心](src/)可单独构建，应用可直接使用 [C++ 接口](include/mushroomnet/mushroom_body.hpp)。[Python 包](python/mushroomnet/)通过 [pybind11](bindings/module.cpp) 调用同一套实现。见[项目计划](PROJECT_PLAN.md)、[容量与串扰报告](https://iamtian-zi.github.io/MushroomNet/results/v0.5/capacity.html)和[三种规则对照](https://iamtian-zi.github.io/MushroomNet/results/v0.4/comparison.html)。

![MushroomNet 将 64 个像素投影到 5,000 个肯扬细胞，选出的 27 个细胞中有 26 个命中类别 7。](docs/assets/architecture.zh-CN.svg)

每个肯扬细胞对 10 条固定输入连接求和。模型先选出得分最高的 50 个细胞，再根据记忆覆盖率调整激活数量。[图中这张手写数字](results/v1.1/README.md#diagram)激活了 27 个细胞，其中 26 个已经关联到类别 7。熟悉度为 26/27，约 0.96。调用 `learn(x, 7)` 后，橙框标出的空缺会被补上。

## v1.1.0 单张 CPU 推理

在 Digits 手写数字任务中，单张推理中位耗时从 44.5 降至 **14.0 微秒**。在本次单张测试中，速度是 **v1.0.0 的 3.18 倍、PyTorch 小型 MLP 的 1.74 倍**。两个 MushroomNet 版本选中的 KC 顺序和各类别得分完全一致。

| 单线程 CPU | 单张中位数 | 单张 P95 | 批量 256 每张 | Top-1 准确率 |
| :--- | ---: | ---: | ---: | ---: |
| MushroomNet 1.1.0 | **14.0 µs** | **27.1 µs** | 10.06 µs | **92.13%** |
| MushroomNet 1.0.0 | 44.5 µs | 85.1 µs | 29.15 µs | **92.13%** |
| PyTorch 2.16 CPU MLP | 24.4 µs | 51.9 µs | **0.35 µs** | 90.65% |

在 i7-1160G7 上使用预处理好的 8 × 8 图像，每种模型计时 10,800 次。新版可在输入能精确缩放为有界整数时并行计算稀疏投影。批量为 32 和 256 时，MLP 吞吐量更高。对普通随机浮点特征，批量 256 时新版比旧版每张多耗时 5.7%。

[复现说明](results/v1.1/README.md) · [原始数据](results/v1.1/comparison.json) · [CPU 接口](docs/API.md)

## v1.0.0 在线训练与内存对照

在此前独立进行的 Digits 测试中，MushroomNet 1.0.0 的**训练速度是对照模型的 6.9 倍，进程内存低 89%**。两个模型按相同顺序学习 1,437 张图，每张只看一次，每看一张就更新一次。MushroomNet 的测试准确率**高出 1.48 个百分点**。

| 指标 | MushroomNet 1.0.0 | PyTorch 2.16.0 CPU MLP |
| :--- | ---: | ---: |
| 单轮训练耗时 | **55.3 ms** | 382.3 ms |
| 预测结束后的进程工作集 | **33.3 MiB** | 303.7 MiB |
| 测试集 Top-1 准确率 | **92.13%** | 90.65% |
| 单张预测中位耗时 | 30.6 µs | **20.2 µs** |
| 模型数组或权重与偏置 | 146.5 KiB | **37.5 KiB** |

MushroomNet 直接更新活跃细胞的关联，无需反向传播和优化器，CPU 路径只需 NumPy 和原生核心。在这次旧版测试中，对照网络单张预测更快，参数也更小。进程工作集还包括运行时、依赖库和数据。

[交互对比五项指标](https://iamtian-zi.github.io/MushroomNet/?lang=zh#compare) · [复现实验脚本](https://github.com/IamTian-Zi/MushroomNet/blob/2baf2d0e3b1ef6062e70617bc26d5738664a5d87/evidence/compare.py) · [原始测量数据](https://iamtian-zi.github.io/MushroomNet/evidence/comparison.json)

<details>
<summary>测试条件、适用范围与独立的发布版基准</summary>

测试使用 Windows 11 笔记本和 Core i7-1160G7。按类别分层做三次 8:2 划分，种子为 123、456、789。每个模型、每次划分都使用独立进程，训练耗时和进程工作集取三次运行的中位数。每个模型计时 10,800 次单张预测，输入为预处理好的 8 × 8 图像，PyTorch 开启推理模式。最高分并列时取最小类别编号。每次测试 360 张，三次合计分别答对 995 和 979 次，测试集之间可能重叠。

二值记忆每次写入平均选中 5,000 个 KC 中的约 28 个。不分组、不回放时，无需保存历史图片，投影表与关联表合计固定为 150,000 字节。PyTorch 对照网络为 64 → 128 → 10 的单线程 MLP，采用 ReLU、交叉熵和学习率 0.05 的 SGD。上述结论限于这组逐样本在线学习实验，改变批量大小或训练策略可能改变排名。

[独立的发布版测试](results/1.0.0/README.md)测得单张预测中位耗时 42.5 µs、P95 为 74.5 µs，进程约占 35 MiB。并列全部判错时准确率为 84.72%，同一划分下 1-NN 为 98.98%。[复现发布版测试](benchmarks/cpu_profile.py)

</details>

在[视觉归巢仿真](https://iamtian-zi.github.io/MushroomNet/?lang=zh#demo)中，学习 192 帧后，同一场景下成功归巢的次数从 **0/24 提升到 24/24**。

## 安装与快速开始

**从 [PyPI](https://pypi.org/project/mushroomnet/) 安装正式版**　已提供 Windows x64 与 Linux x86-64（glibc ≥ 2.31）的标准 CPython 3.10～3.14 安装包。普通 CPU 使用只需要 NumPy，pip 会自动安装依赖。

~~~bash
python -m pip install mushroomnet
python -c "import mushroomnet as mn; print(mn.__version__)"
python -m mushroomnet.visual_homing --output mn-demo
~~~

<details>
<summary>Linux 安装与版本排查</summary>

选择已安装且支持 venv 的 CPython 3.10～3.14。下面以 Python 3.12 为例，保留系统自带的 Python。

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -U mushroomnet
python -c "import mushroomnet as mn; print(mn.__version__)"
```

如果镜像仍返回旧版，可从官方源指定安装 `python -m pip install --no-cache-dir --index-url https://pypi.org/simple mushroomnet==1.4.0`。如果提示找不到匹配版本，先看上方是否有网络超时，再用 `python -V`、`uname -m`、`getconf GNU_LIBC_VERSION` 核对环境。[Windows 与 Linux 安装验证](results/1.4.0/README.md)

</details>

打开 `mn-demo/report.html` 查看归巢实验。在 Colab 新建 CPU 运行时执行 `%pip install mushroomnet`，也可以[打开示例](https://colab.research.google.com/github/IamTian-Zi/MushroomNet/blob/main/examples/MushroomNet.ipynb)。用完后请断开并删除运行时。

[正式版安装验证](results/1.4.0/README.md) · [预览版历史记录](results/1.0.0rc2/README.md)

从源码仓库运行 `python examples/quickstart.py`，预期打印 `[0, 1, 0, 1]`。Windows 建议使用 pip 自动解析的兼容新版 NumPy，最低版本 1.23.0 在 pytest 下有[间歇性 DLL 加载问题](results/v1.0-preview/README.md)。只收到单个 wheel 时可用 `python -m pip install 路径.whl` 安装。这里及下文的 python 均指目标虚拟环境的解释器。源码安装运行 `python -m pip install .`，需要 C++17 编译器，构建系统使用 CMake 3.18 或更新版本。Windows 可用 MSVC，也可在装有 MinGW-w64 与 Ninja 的 PowerShell 中先设置 `$env:CMAKE_GENERATOR = "Ninja"` 和 `$env:CXX = "C:/msys64/ucrt64/bin/g++.exe"`。

~~~python
import numpy as np
import mushroomnet as mn

x = np.eye(4, dtype=np.float32)
y = np.array([0, 1, 0, 1])
model = mn.MushroomBody(4, kc_dim=128, fan_in=2, top_k=8, output_dim=2,
                        learning_rule="count", seed=123)
model.fit(x, y)
scores = model.predict_batch(x)
print(scores.argmax(axis=1).tolist())  # [0, 1, 0, 1]
~~~

这是四个训练样本的回忆检查。若需要拒绝陌生输入，用 `model.predict_label(x[0])` 并处理返回值 `None`。安装可选模块用 `python -m pip install "mushroomnet[torch]"`，已安装本地 wheel 的环境也可单独安装匹配设备的 PyTorch 2 或更高版本。

- [使用说明与版本迁移指南](docs/API.md)涵盖输入形状、批量训练、保存加载、PyTorch 和设备迁移。
- [正式版验证结果](results/1.4.0/README.md)记录两个平台的干净环境安装测试。[预览版验证结果](results/v1.0-preview/README.md)保留旧模型兼容性测试。[发布清单](docs/RELEASE.md)说明如何构建和检查发行包。
- 以下各版本实验用于解释功能及复现历史数据。复现旧基准时使用对应版本的独立环境。

## v0.9.5 自动选择 Top-K 算法

在支持 `fused` 的 Linux CUDA 环境中，默认由 GPU 按样本选择算法。`topk_algorithm` 负责找出有序候选，`adaptive_k` 负责决定实际激活多少个 KC，两者可以独立设置。CPU 和通用 PyTorch 后端保留各自原来的算法。导入包和运行 CPU 仍无需 PyTorch。

~~~python
import numpy as np
import mushroomnet as mn

model = mn.MushroomBody(784, kc_dim=100_000, output_dim=10,
                        top_k=50, topk_algorithm="auto").cuda()
print(model.stats()["cuda_backend"])  # 检查是否为 fused
x = np.random.default_rng(42).random((64, 784), dtype=np.float32)
x[1::2] = 0
model.fit(x, np.arange(64) % 10)
for mode in ("radix", "filter", "auto"):
    model.topk_algorithm = mode
    scores = model.predict_batch(x)
    print(mode, model.last_topk_algorithm)
~~~

| 设置 | 行为 |
|---|---|
| `auto`，默认 | 小规模调用直接使用基数排序。其余调用在 GPU 上每行等距抽样 32 次，根据非零数和不同值数量选择算法。 |
| `radix` | 固定使用稳定基数排序。适合大量并列或低灰度级的输入。 |
| `filter` | 固定尝试分桶筛选，要求 `top_k <= 64`。边界桶完整保留，局部候选超过 128 或分区太短时自动使用完整排序。 |

修改属性从下次投影开始生效，无需重建模型。`model.last_topk_algorithm` 表示最近一次投影为各行选择的路径，`mixed` 表示同批用了两种路径。它不统计分区内部的回退。在 CPU、通用 PyTorch 后端或首次投影前为 `None`。使用 `Trainer` 或 `MushroomLayer` 时可通过 `.memory.topk_algorithm` 设置。算法选择属于运行时偏好，模型存档保持兼容，`mn.load` 和 `from_bytes` 恢复后默认使用 `auto`。PyTorch 的 `load_state_dict` 保留接收方的设置。

**复现**　将[自包含笔记本](https://github.com/IamTian-Zi/MushroomNet/blob/gh-pages/results/v0.9.5/MushroomNet_v0_9_5.ipynb)上传到 Colab，选 GPU 运行全部单元。使用本地 Linux CUDA 环境时安装 v0.9.5 和 torchvision，将 [v0.9.4 归档笔记本](https://github.com/IamTian-Zi/MushroomNet/blob/gh-pages/results/v0.9.4/MushroomNet_v0_9_4.ipynb)放入 `results/v0.9.4/` 目录。第一条命令重新计时并写入同名文件，第二条校验[逐轮计时](results/v0.9.5/dispatch.json)并生成[交互报告](https://iamtian-zi.github.io/MushroomNet/results/v0.9.5/dispatch.html)，第三条重建实验笔记本。

~~~bash
python -m benchmarks.dispatch
python -m benchmarks.dispatch_report
python -m benchmarks.colab_dispatch
~~~

## v0.9.4 GPU 训练并发

在 Colab Tesla T4 上与 v0.9.3 同卡对比，有序在线学习中位加速 1.31×，端到端训练 1.62×。108 组训练的模型快照和 31,104 行分数完全相同。[交互报告](https://iamtian-zi.github.io/MushroomNet/results/v0.9.4/training.html)可按数据集、记忆规则和任务查看六轮实测的中位数，另含只改变预提交顺序的对照。

在下文所列的 `fused` 环境中，`model.fit`、`model.learn_batch` 和 `Trainer.fit` 默认启用优化。调用方式与旧版相同。模型在 CPU 上运行时仍无需安装 PyTorch。Windows 或不具备编译条件的环境继续使用原有后端。

~~~python
import numpy as np
import mushroomnet as mn

model = mn.MushroomBody(784, kc_dim=5000, output_dim=10, learning_rule="count").cuda()
print(model.stats()["cuda_backend"])
x = np.random.default_rng(17).random((256, 28, 28), dtype=np.float32)
y = np.arange(len(x)) % 10
trainer = mn.Trainer(model, strategy="adaptive", seed=123)
trainer.fit([(x, y)])  # 也可传入 PyTorch Dataset 或 DataLoader
print(trainer.history[-1])
~~~

训练批量跨越多个内部分块时，GPU 可以提前计算下一块的有序候选。主机由 C++ 按原顺序写入，保持逐条自适应 K、衰减时钟和写入前分数。回放使用当时缓存的完整候选，每次写入重新判断 K。传入 `on_step` 时保留逐条回调，自定义优先级和图像增强也保留逐样本语义。优化不会提前消费下一批数据。`MUSHROOMNET_CUDA_BACKEND=torch` 可切换到通用 PyTorch 实现。

**复现历史训练对比**　上传[自包含笔记本](https://github.com/IamTian-Zi/MushroomNet/blob/gh-pages/results/v0.9.4/MushroomNet_v0_9_4.ipynb)到 Colab，选 GPU 并全部运行。以下命令适用于 v0.9.4 归档源码和安装包。第一条重测并更新原始数据，第二条仅校验数据并生成报告，第三条重新打包笔记本。请保留 v0.9.3 原始笔记本作为基线。

~~~bash
python -m benchmarks.training
python -m benchmarks.training_report
python -m benchmarks.colab_training
~~~

## v0.9.3 并行 CUDA 投影与分区 Top-K

在同一块 Colab Tesla T4 上与 v0.9.2 配对测试，预热后批量推理中位加速 3.42×，有序在线学习 2.46×，三个图像子集的端到端训练 1.29×。首次启用 CUDA 含编译耗时 10.30 秒。32,076 行预测类别全部一致，分数最大绝对差为 3.33 × 10⁻¹⁶。可在[交互报告](https://iamtian-zi.github.io/MushroomNet/results/v0.9.3/parallel.html)中按批量和记忆机制查看耗时，或查阅[并发对照与测试范围](PROJECT_PLAN.md#511-v093-gpu-并行投影与分区-top-k)。

`import mushroomnet` 和 CPU 训练继续按需加载依赖。调用 `.cuda()` 或 `.to("cuda:0")` 后，库会在支持的环境中编译并使用并行内核。初次调用含编译成本，同一进程、同一显卡架构复用编译结果。训练仍按输入次序更新记忆。

~~~python
import mushroomnet as mn
import numpy as np

model = mn.MushroomBody(input_dim=784, kc_dim=100_000,
                        output_dim=10, learning_rule="count").cuda()
print(model.device, model.stats()["cuda_backend"])
images = np.random.default_rng(42).random((256, 28, 28), dtype=np.float32)
before = model.learn_batch(images, np.arange(256) % 10)
after = model.predict_images(images)
model.cpu()
~~~

在迁移到 GPU 之前设置环境变量 `MUSHROOMNET_CUDA_BACKEND` 选择路径。已经在同一张卡上的模型可先调用 `.cpu()` 再迁回。

| 设置 | 行为 |
|---|---|
| `auto`，默认 | Linux 上有可用的 `nvcc`、兼容的 CUDA 工具包和 CUB，且 `top_k` 与 `output_dim` 均不超过 128 时尝试编译。编译不支持时警告并使用 PyTorch CUDA |
| `torch` | 使用 v0.9.2 的 PyTorch 实现，无需本机编译 CUDA 源码 |
| `fused` | 强制启用新内核。不满足条件时抛出错误，适合验证测速路径 |

Windows 本机仍可使用 CPU 或具有 CUDA 支持的 PyTorch 后端。`auto` 只在两种 GPU 后端之间选择。没有 CUDA 设备时，显式申请 GPU 仍会报错。模型存档不包含编译产物或设备编号。

**复现历史版本**　上传[配对实验 Notebook](https://github.com/IamTian-Zi/MushroomNet/blob/gh-pages/results/v0.9.3/MushroomNet_v0_9_3.ipynb)到 Colab，选择 GPU 并运行全部单元。两版源码均已内嵌。库的 CUDA 路径只需要 PyTorch 和对应工具链，真实图像测速还需要 torchvision。以下命令适用于 v0.9.3 归档源码和对应的安装包。重跑会更新同名结果，第三条只对已有数据做验收并生成离线报告。

~~~sh
python -m benchmarks.parallel --images MNIST FashionMNIST CIFAR10
python -m benchmarks.concurrency
python -m benchmarks.parallel_report
python -m benchmarks.colab_parallel
~~~

本地构造对照时，基准脚本从随项目保存的 v0.9.2 Notebook 读取原始 Python 实现，核对旧后端的 SHA-256，并检查 C++ 核心和绑定源码一致。请保留原始 v0.9.2 Notebook。

## v0.9.2 设备管理和可选 CUDA 后端

普通导入、NumPy 训练、保存和加载均不依赖 PyTorch。`.to("cuda")` 会按需导入 PyTorch，需要可用的 CUDA 版 PyTorch 和 NVIDIA GPU。请求不可用设备会报错，原模型仍可使用。

~~~python
import mushroomnet as mn

model = mn.MushroomBody(input_dim=784, output_dim=10, learning_rule="count")
trainer = mn.Trainer(model, strategy="adaptive")
print(model.device)             # cpu
trainer.to("cuda:0")            # 等价于 model.cuda(0)，二者共享模型
print(model.device)             # cuda:0
print(model.stats()["device_bytes"])
model.cpu()                     # 原地切回 CPU，保留所有写入
~~~

`MushroomBody` 和 `Trainer` 的 `device` 为字符串。`MushroomLayer` 继承 `nn.Module`，其 `device` 为 `torch.device`，支持随父模块迁移。张量输出为输入设备上的 float64。未指定设备时使用 CPU，给 CPU 模型传 GPU 张量不会自动把模型搬到 GPU。单独加载的模型在 CPU 上恢复。已迁移的层加载 `state_dict` 时保留设备。

CUDA 模式批量计算稀疏投影、候选排序和推理读出。自适应 K 的在线选择、分组、衰减和写入在 C++ 端逐条执行。训练期间 CPU 保留源记忆，推理镜像在写入后下次批量预测时刷新。`stats()["device_bytes"]` 只统计常驻张量，显存峰值还包含临时矩阵。小批量需考虑传输和同步开销。

在[交互报告](https://iamtian-zi.github.io/MushroomNet/results/v0.9.2/device.html)切换三种记忆机制、批量大小和数据集，查看同一台 Colab 上 CPU 与 Tesla T4 的实际耗时。144 组对照中没有预测类别变化，84 组训练快照相同。三个图像子集的训练加速比中位数为 1.54×，合成输入推理有 20/60 组 GPU 更快。

复现历史版本时，在 Colab 选择 GPU 运行时，打开[v0.9.2 自包含 Notebook](https://github.com/IamTian-Zi/MushroomNet/blob/gh-pages/results/v0.9.2/MushroomNet_v0_9_2.ipynb)运行全部单元格。脚本会编译内置源码、运行测试、测量同机 CPU 和 GPU 并下载包含两份 JSON 和报告的压缩包。仅重新生成已有数据的报告可运行 `python -m benchmarks.device_report`。

## v0.9.1 用 PyTorch 数据集训练与回放

`Trainer` 接收 `MushroomBody` 或 `MushroomLayer`，默认 `standard` 直接顺序学习。可选 `replay` 随机回放、`balanced` 类别均衡、`hard` 难例优先、`novelty` 陌生优先和 `adaptive` 自适应。原有 `model.fit(x, y)` 仍然可用。参见[交互报告](https://iamtian-zi.github.io/MushroomNet/results/v0.9.1/training.html)和[计划第 5.9 节](PROJECT_PLAN.md)。

以下离线示例需要安装 `pip install ".[experiments]"`，只用自己的 PyTorch 数据可安装 `pip install ".[torch]"`。示例按一个固定划分训练，完整实验包含五个划分。

~~~python
import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
import mushroomnet as mn

digits = load_digits()
train, test = train_test_split(range(len(digits.target)), test_size=0.2,
                               stratify=digits.target, random_state=123)
x = torch.tensor(digits.images, dtype=torch.float32) / 16
y = torch.tensor(digits.target, dtype=torch.long)
ds = TensorDataset(x[train], y[train])
loader = DataLoader(ds, batch_size=64, shuffle=False)
model = mn.MushroomBody(input_dim=64, output_dim=10, learning_rule="count")
trainer = mn.Trainer(model, strategy="adaptive", replay_size=2048,
                     replay_ratio=256 / len(ds), seed=123)
trainer.fit(loader, epochs=1)
print(trainer.history[-1])
pred = model.predict_images(x[test].numpy()).argmax(axis=1)
print((pred == y[test].numpy()).mean())
~~~

- 可将 `trainer.fit(loader)` 换成 `trainer.fit(ds, batch_size=64)`。裸 `Dataset` 默认按顺序组成批次，传入已有 `DataLoader` 时沿用它的采样顺序。允许 `IterableDataset` 和产生 `(x, y)` 的可迭代对象，无限流要用 `max_batches` 限制每轮长度。多轮需要可重复迭代的数据源。
- 单条样本为向量或图像，标签为从 0 开始的整数。批量输入支持 `[B,D]`、`[B,H,W]` 和四维图像，标签形状为 `[B]`。输入支持 float32、float64 和 uint8。PIL 图片请先用数据集变换转为张量。uint8 转 float32 时不自动缩放。张量会脱离梯度图，训练器在 CPU 上管理回放池和有序写入。
- 每轮先按输入顺序写入，再从本轮候选池回放。`replay_size` 默认 1,000，池满后用蓄水池抽样。`replay_ratio` 默认 0.25，范围 0～1，额外次数为样本数乘比例后四舍五入。`standard` 或比例 0 均不建池。跨轮保留模型，池每轮清空。`group` 同时标记原始写入与回放。`on_step` 接收本轮累计写入次数。
- `trainer.history` 逐轮记录原始条数、回放次数、池大小、特征字节数和回放标签计数。模型快照保留学习结果，训练器的随机数状态和历史单独管理。训练器的 `seed` 控制抽样，使用 `shuffle=True` 时还需自行固定加载器随机源。
- 自定义优先级可传 `strategy=lambda info: info.error + 0.2 * info.rarity`，返回值越大越优先。可选 `augment(image, label, rng)` 在每次回放时接收 NumPy 副本、标签和随机数生成器，返回同形状图像与标签。对方向敏感的任务，镜像增强时要同步修正标签。

运行 `python -m experiments.training` 可重做 315 组对照。已有 [summary.json](results/v0.9.1/summary.json) 时，追加 `--report-only` 可离线重新生成报告。

## v0.9 图像批量处理、模型保存与 PyTorch

打开[交互报告](https://iamtian-zi.github.io/MushroomNet/results/v0.9/classification.html)可以逐张检查手写数字的预测、并列和拒绝结果，也可以比较葡萄酒分类。只使用 NumPy 和模型保存功能时，无需安装 PyTorch。需要张量接入或完整复现实验时，分别使用 `pip install ".[torch]"` 或 `pip install ".[experiments]"`。

### 图像批量处理会改变结果吗？

固定模型时，`predict_images` 的每行等同于把该图按 C 顺序展平后调用 `predict`。已验证 336 组手写数字批量配置，最大绝对误差为 0。`learn_batch` 按原顺序先预测再写入，返回每一步写入前的分数。`fit` 同样按顺序追加写入，只返回模型。两者不会自动清空、打乱或反复训练。

~~~python
import numpy as np
import mushroomnet as mn

m = mn.MushroomBody(input_dim=64, output_dim=10, learning_rule="count")
images = np.random.default_rng(9).random((32, 8, 8), dtype=np.float32)
labels = np.arange(32) % 10
online = m.learn_batch(images, labels, group="A")  # 每张都能看见前面的写入
scores = m.predict_images(images, threads=0)        # 全批使用学习后的记忆
np.testing.assert_array_equal(scores, np.stack([m.predict(x.ravel()) for x in images]))
m.save("digits_example.mnet")
restored = mn.load("digits_example.mnet")
np.testing.assert_array_equal(scores, restored.predict_images(images))
restored.fit(images[:4], labels[:4], group="B")     # 可继续学习
~~~

- `predict_images` 支持 `(N,H,W)`、`(N,C,H,W)` 和 `(N,H,W,C)`，每张元素数必须等于 `input_dim`。`fit` 和 `learn_batch` 也接受 `(N,D)`。原来的 `predict_batch` 仍接收二维浮点特征。
- 图像可用 uint8、float32 或 float64。uint8 按原数值转为 float32。接口只按逻辑顺序展平，不自动转置通道、缩放、归一化或提取 Sobel 特征。单张彩色图需先加批量轴。训练和推理必须沿用相同通道顺序、像素范围与预处理。原归巢网络仍应传入相机产生的 750 维特征。
- 先对整批 `predict_images` 再统一写入，与边预测边写入的观测时刻不同。仅改变 `learn_batch` 的分块大小、保持顺序和组名不变时，逐步分数和最终状态一致。改变样本顺序可能影响自适应 K 和衰减记忆。
- `m.save(path)` 先写同目录临时文件再替换目标。`mn.load(path)` 恢复实际连接、各组贡献、巩固状态、时钟和拒绝策略。`m.to_bytes()`、`mn.MushroomBody.from_bytes(data)` 支持内存传递。文件不包含旧的 `ForwardState`、输入预处理、外部特征网络或类别名称。CRC32 用于发现意外损坏，不能验证文件来源。

### PyTorch 接入

~~~python
import torch
import mushroomnet as mn
from mushroomnet.torch import MushroomLayer

layer = MushroomLayer(mn.MushroomBody(input_dim=64, output_dim=10))
x = torch.rand(32, 1, 8, 8)
y = torch.arange(32) % 10
layer.fit(x, y)
scores = layer(x)                       # (32, 10)，float64
torch.save(layer.state_dict(), "memory.pt")
copy = MushroomLayer(mn.MushroomBody(input_dim=64, output_dim=10))
copy.load_state_dict(torch.load("memory.pt", weights_only=True))
assert torch.equal(copy(x), scores)
~~~

`MushroomLayer` 共享传入的记忆模型，`load_state_dict` 用恢复的模型替换 `layer.memory`。可直接放入 `nn.Sequential` 接收特征。前向只读，训练调用 `fit` 或 `learn_batch`。默认 CPU 模式下输入张量脱离计算图后送到 CPU，结果回到输入设备，梯度不会穿过稀疏记忆层。可单独训练前端并冻结后提取特征。本次实际验证的是 CPU。

### 复现实验与使用示例模型

~~~powershell
.\.venv\Scripts\python.exe -m pip install ".[experiments]"
.\.venv\Scripts\python.exe -m experiments.classification
~~~

在项目根目录加载[数字计数模型](results/v0.9/digits_count.mnet)，使用与训练一致的 8 × 8 灰度预处理。分类实验用最高分选类别，`predict_label` 另有默认拒绝阈值，沿用归巢设置会拒绝很多手写数字。详见[计划第 5.8 节](PROJECT_PLAN.md)。

~~~python
import numpy as np
from sklearn.datasets import load_digits
import mushroomnet as mn

model = mn.load("results/v0.9/digits_count.mnet")
images = load_digits().images[:16].astype(np.float32) / 16
print(model.predict_images(images).argmax(axis=1))
~~~

## v0.8 批量推理与 CPU 加速

在[交互报告](https://iamtian-zi.github.io/MushroomNet/results/v0.8/batch.html)选择批量大小，可以比较逐帧、批量标量、SIMD 和不同线程数的延迟、吞吐量与峰值内存。

~~~python
import numpy as np
import mushroomnet as mn

model = mn.MushroomBody()
x = np.random.default_rng(8).standard_normal((256, 750), dtype=np.float32)
model.learn(x[0], 0, group="A")
model.learn(x[1], 1, group="B")
scores = model.predict_batch(x)                 # (256, 2)，保持输入顺序
serial = model.predict_batch(x, threads=1, simd=False)
np.testing.assert_array_equal(scores, serial)
np.testing.assert_array_equal(scores[0], model.predict(x[0]))
print(model.simd_available())
~~~

- 输入是形状为 `(帧数, input_dim)` 的 float32 或 float64 NumPy 数组。输出是 `(帧数, output_dim)` 的 float64 分数矩阵。支持空批次和非连续输入。对齐、本机字节序、C 连续的两种输入均直接读取，按需转换为双精度计算。其他布局会先复制到连续数组。
- `threads=0` 默认按每 32 帧一个线程向下取整，最少一个。`threads=1` 禁用并行。正数是请求上限，实际线程数还受硬件并发数和可分配数据块数限制。
- `simd=True` 默认在支持 AVX2 的 x86 GCC/Clang 构建上同时计算四帧。未支持的平台、关闭 SIMD 或剩余不足四帧时使用标量路径。`simd_available()` 报告当前构建和 CPU 的共同支持情况。
- 批量推理只读取当前记忆，不推进衰减时钟，不生成可学习的前向状态。需要拒绝预测或延迟学习时使用 `forward`。推理期间请勿修改输入和模型。Python 调用持有 GIL，批内并行由 C++ 工作线程完成。

以下是 v0.8 的历史基准，脚本会检查版本。请在安装了 v0.8.0 的单独虚拟环境运行，将命令中的 `.venv` 换为该环境路径。见[逐轮计时](results/v0.8/timings.csv)、[配置汇总](results/v0.8/batch.csv)和[计划第 5.7 节](PROJECT_PLAN.md)。

~~~powershell
.\.venv\Scripts\python.exe -m pip install --no-deps --target build/baseline070 .\dist\mushroomnet-0.7.0-cp314-cp314-win_amd64.whl
.\.venv\Scripts\python.exe -I benchmarks/batch.py
~~~

## v0.7 持续学习、记忆巩固与选择性遗忘

打开[交互报告](https://iamtian-zi.github.io/MushroomNet/results/v0.7/continual.html)，切换记忆规则并拖动时间轴，可以查看模型从 A 切换到 B 再回到 A 时的表现。二值模式下，巩固将 A 的旧视角保留率从 73.83% 提高到 99.33%，陌生地图 C 的误接收率也从 45.83% 升至 64.43%。因此巩固由调用者显式启用，默认自适应 K 保持开启。

~~~python
import numpy as np
import mushroomnet as mn

m = mn.MushroomBody()
x = np.arange(750, dtype=np.float32)
m.learn(x, 0, group="A")
m.consolidate("A")
m.forward(x).learn(1, group="B")    # 有意为同一输入写入冲突标签
assert m.predict_label(x) == 0       # 优先使用受保护的 A
m.release("A")
assert m.forward(x).reason == "tie"  # 解除保护后两组都可见
print(m.groups)
assert m.forget("B") == 1            # 返回删除的写入条数
assert m.predict_label(x) == 0
assert m.stats()["samples_seen"] == 2
~~~

- `group` 是写入时可选的非空字符串。预测无需指定组。旧代码可照常使用 `learn(x, y)`，未命名写入不能单独删除。已有的未命名记忆会在首次分组时保留。
- `consolidate(name)` 保护该组使用的 KC，包括后续向该组写入的 KC。共享位置只读已巩固组的贡献，多个巩固组可以共同参与。其他组的写入仍会记录。衰减模式暂停受保护组的衰减，`release(name)` 解除保护后从当前时刻继续衰减。
- `forget(name)` 删除该组的历史贡献和保护，保留其他组的实际写入及经过的时间。它不会撤销自适应 K 当时选出的编号，也不会修改旧 `ForwardState` 的快照。调用 `state.read()` 可按原编号重读当前记忆。无效组名会抛出异常。`clear_memory()` 会清空全部记忆、分组与时钟。
- `m.groups` 给出各命名组的写入数、记录的突触数和巩固状态。`stats()["group_bytes"]` 统计分组存储的索引、突触数据和保护标记，已计入 `storage_bytes`，不含容器和分配器开销。普通未分组模式无此项数据开销。

在仓库根目录运行以下命令可生成[分组实验记录](results/v0.7/runs.csv)、[随机向量对照](results/v0.7/vectors.csv)、[汇总 JSON](results/v0.7/summary.json)和交互报告。指标定义和限制见[项目计划第 5.6 节](PROJECT_PLAN.md)。

~~~powershell
.\.venv\Scripts\python.exe -m experiments.continual
~~~

## v0.6 陌生场景与拒绝预测

[离线交互报告](https://iamtian-zi.github.io/MushroomNet/results/v0.6/rejection.html)可以调整两个阈值，查看 48 张新地图上的误接收和原地图上的误拒。默认二值模式在独立测试中拒绝了 51.87% 的陌生视角，误拒了 7.41% 的熟悉视角。原地图的方向预测保留 200/216 帧，保留的 200 帧全部正确。新地图上仍有近半视角被接受，应用中需自行验证阈值。

~~~python
import numpy as np
import mushroomnet as mn

x = np.arange(750, dtype=np.float32)
model = mn.MushroomBody()
state = model.forward(x)
print(state.output, state.novelty, state.conflict, state.confidence)
print(state.unknown, state.reason, state.label)   # True, no_evidence, None
state.learn(0)                                  # 收到可靠标签后仍可学习
assert state.label is None                      # 保留写入前的判断
assert model.predict_label(x) == 0              # 重新观察后可以回答
model.learn(x, 1)
ambiguous = model.forward(x)
assert ambiguous.reason == "tie" and ambiguous.label is None

policy = mn.RejectionPolicy(min_familiarity=0.8, min_confidence=0.4)
print(ambiguous.decide(policy))                  # 复用已有前向快照
custom = mn.MushroomBody(policy=policy)          # 为后续帧设置策略
~~~

- `model.predict(x)` 继续返回完整分数，原归巢控制器照常使用分差。需要拒绝时调用 `model.predict_label(x)` 或读取 `state.label`，用 `is None` 判断拒绝，通道 0 是有效答案。
- `state.coverage` 逐通道衡量本帧活跃 KC 的记忆覆盖。`novelty` 越大越陌生，`conflict` 越大表示最高两项越接近，`confidence` 同时考虑获胜通道的覆盖和领先程度。三者范围均为 [0, 1]，没有概率校准。公式和评估范围见[计划第 5.5 节](PROJECT_PLAN.md)。
- `state.unknown` 表示拒绝给出标签。`reason` 依次区分 `no_evidence`、`tie`、`novel`、`low_confidence` 和 `accepted`。前两种始终拒绝。若只想读取偏好，直接用 `state.output`。拒绝本身不会自动学习或遗忘。
- `policy=None` 默认按规则选取最低熟悉度和最低置信度。二值为 (0.69, 0.33)，计数为 (0.70, 0.55)，衰减为 (0.39, 0.36)。`model.policy` 可查看实际设置。显式构造 `mn.RejectionPolicy()` 采用二值参数。这些值来自默认自适应 K 和模拟归巢任务，调整学习规则、衰减率或数据分布后建议重新校准。

在仓库根目录运行以下命令，生成[逐帧 CSV](results/v0.6/predictions.csv)、[汇总 JSON](results/v0.6/summary.json)、交互报告和[原控制器归巢对照](https://iamtian-zi.github.io/MushroomNet/results/v1.0-preview/adaptive/report.html)。

~~~powershell
.\.venv\Scripts\python.exe -m experiments.rejection
.\.venv\Scripts\python.exe -m mushroomnet.visual_homing
~~~

## v0.5.1 自适应 K（默认开启）

默认先按投影分数选出 50 个候选 KC，依据当前记忆的熟悉程度保留其中排名靠前的 25 至 50 个。陌生输入保留更多，熟悉输入保留更少。要沿用 v0.5 的固定长度、固定编号语义，创建模型时传入 `adaptive_k=False`。

~~~python
import numpy as np
import mushroomnet as mn

model = mn.MushroomBody()                    # 默认自适应，25 到 50
fixed = mn.MushroomBody(adaptive_k=False)    # 始终选 50 个
custom = mn.MushroomBody(min_k=10, top_k=50)
x = np.arange(750, dtype=np.float32)
state = model.forward(x)
print(state.k)                               # 空记忆下为 50
state.learn(0)
print(model.forward(x).k)                    # 已熟悉，变为 25
model.adaptive_k = False                     # 不清空现有记忆
print(model.forward(x).k)                    # 后续恢复固定 50
model.adaptive_k = True
~~~

- `top_k` 是上限，`min_k` 默认为上限的一半向上取整，须满足 `1 <= min_k <= top_k <= kc_dim`。开关支持二值、计数和衰减三种规则。固定模式只使用 `top_k`。
- `state.k` 是这一帧实际使用的 K。已有 `ForwardState` 的编号不随写入、清空或开关切换而变化。`state.read()` 按原编号读当前记忆，`model.predict(x)` 会重新选 K，两者可能不同。
- `stats()["activation_ratio"]` 保留上限 `top_k / kc_dim`。实际写入均值见 `mean_write_k` 和 `mean_write_ratio`，包括切换模式之前的写入，清空后归零。

在项目根目录运行以下命令，分别生成[自适应报告](https://iamtian-zi.github.io/MushroomNet/results/v1.0-preview/adaptive/report.html)、[固定报告](https://iamtian-zi.github.io/MushroomNet/results/v1.0-preview/fixed/report.html)和[三组对照](results/v0.5.1/summary.json)。第一条命令可加 `--min-k 10 --top-k 50` 自定范围，建议同时用 `--output` 指向新目录。

~~~powershell
.\.venv\Scripts\python.exe -m mushroomnet.visual_homing --frames
.\.venv\Scripts\python.exe -m mushroomnet.visual_homing --no-adaptive-k
.\.venv\Scripts\python.exe -m experiments.adaptive_k
~~~

v0.4 和 v0.5 的历史对照脚本显式使用固定 K。原始 JavaScript 网页继续作为固定 K 参考。下文的历史结果以各节所列设置为准。

## v0.5 容量、串扰与性能

打开[离线交互报告](https://iamtian-zi.github.io/MushroomNet/results/v0.5/capacity.html)切换固定 K、固定激活比例或固定 KC 数量。报告中的错误证据占比衡量一对相近视图间的干扰，少数侧准确率衡量标签频次不平衡时的方向判断。指标定义、阈值和实验限制见[项目计划第 5.3 节](PROJECT_PLAN.md)。

从项目根目录运行。第一条命令会重新测量并覆盖同名结果。只想重建报告时使用第二条命令。

~~~powershell
.\.venv\Scripts\python.exe -I experiments/capacity.py --jobs 3
.\.venv\Scripts\python.exe -I experiments/capacity.py --stage summary
~~~

- [配置](experiments/capacity.json)列出 N、K、投影种子、随机输入种子、检查点、扰动与计时参数。`--output` 指定新目录，`--resume` 复用同配置和版本的原始记录。修改实验代码后应使用新输出目录或完整重跑。
- `--stage run` 执行单通道容量实验、陌生地图、归巢和扰动测试。`--stage bias` 对比高频与低频输入。`--stage perf` 在新进程中依次测量各配置的单帧延迟及峰值内存。`--jobs` 仅控制前两项的并发进程数。不同系统的时间和进程峰值可能不同。
- [原始记录](results/v0.5/raw/)含每次测量的探针分数、活跃集合交集大小、计数证据、到巢结果和纳秒计时。[逐种子汇总](results/v0.5/runs.csv)、[配置汇总](results/v0.5/settings.csv)、[容量曲线](results/v0.5/capacity.csv)、[成对干扰](results/v0.5/pairs.csv)、[扰动](results/v0.5/transfer.csv)和[轨迹统计](results/v0.5/routes.csv)由同一批原始记录生成。

可用 `mn.MushroomBody(kc_dim=100_000, top_k=50, adaptive_k=False, seed=123)` 复测在本地图上兼顾归巢和成本的固定 K 配置。

## v0.4 选择记忆规则

~~~python
import numpy as np
from mushroomnet import MushroomBody

x = np.arange(750, dtype=np.float32)
for rule in ("binary", "count", "decay"):
    model = MushroomBody(learning_rule=rule)
    state = model.forward(x)
    for _ in range(99):
        state.learn(0)
    state.learn(1)
    print(rule, state.read_evidence(), state.read())
~~~

| 模式 | `model.evidence(x)` | `model.predict(x)` | `model.weights` |
|---|---|---|---|
| `binary`（默认） | 已标记 KC 比例 | 各通道独立熟悉度 | uint8，1 未标记，0 已标记 |
| `count` | 每个活跃 KC 的平均计数 | 各通道证据占比 | uint64，初始为 0 |
| `decay` | 平均折扣计数 | 各通道证据占比 | float64，读取时已折算到当前写入序号 |

没有证据时所有输出均为零。占比只表示偏好，不能单独代表证据强度或校准概率。`state.evidence` 与 `state.output` 保存前向时的原始证据和预测，`state.read_evidence()` 与 `state.read()` 通过原活跃编号读取当前记忆。

使用 `MushroomBody(learning_rule="decay", decay=0.95)` 设置保留率。每次成功写入先将所有旧计数乘以保留率，再给当前标签的活跃突触加一。默认 0.95，范围为 [0, 1]。0 仅保留最后一次写入，1 不衰减。读取不会推进时钟，延迟反馈按写入次序计时。只有衰减模式接受该参数。

从仓库根目录运行以下命令生成[对照报告](https://iamtian-zi.github.io/MushroomNet/results/v0.4/comparison.html)、[结果汇总](results/v0.4/summary.json)及原始 CSV。实验包含重复视图、不同 KC 重叠比例、标签切换和六种配置的配对归巢。交互报告可切换衰减保留率、训练比例和新旧输入。

~~~powershell
.\.venv\Scripts\python.exe -I experiments/compare_memory.py --output results/v0.4
~~~

## v0.3.1 一次编码，多次读写

同一帧需要先预测、再学习、再检查结果时，用 `forward` 保存选中的 KC 编号和前向时的分数。单次预测和单次写入仍可分别使用 `predict` 和 `learn`。

~~~python
import numpy as np
import mushroomnet as mn

model = mn.MushroomBody()
x = np.arange(750, dtype=np.float32)
state = model.forward(x)
print(state.active[:5])  # 前五个活跃 KC 编号
print(state.output)      # 前向时的分数 [0. 0.]
state.learn(1)           # 也可在处理其他帧之后补上标签
print(state.read())      # 当前分数 [0. 1.]
print(state.output)      # 历史分数仍是 [0. 0.]
~~~

- 每次 `forward` 只编码一次，不写入记忆。`state.active`、`state.output` 和 `state.read()` 均返回独立数组，外部修改不会影响状态。
- `state.learn(y)` 按原有规则写入创建它的模型并计数。多个状态共享该模型的实时权重，调用顺序由应用决定。`clear_memory()` 后历史输出保留，`read()` 读取已清空的记忆，旧状态仍能重新学习。
- 状态保留原生模型的引用，不保留输入图像或特征。二值模式下每帧的编号和分数有效数据为 K × 4 + 输出数 × 8 字节，另有对象和分配器开销。延迟反馈完成后可释放不再需要的状态。

### 复现性能测试

这是 v0.3.1 的历史对照。请在装有 v0.3.1 的单独虚拟环境运行，另在 `build/baseline030` 准备 v0.3.0 基线。以下命令适用于项目现有的 Windows x64 CPython 3.14 安装包。已经准备好基线时仅需第二条命令。

~~~powershell
.\.venv\Scripts\python.exe -m pip install --no-deps --target build/baseline030 .\dist\mushroomnet-0.3.0-cp314-cp314-win_amd64.whl
.\.venv\Scripts\python.exe -I benchmarks/forward.py --warmup 4 --rounds 30
~~~

[测试脚本](benchmarks/forward.py)先对比两个安装包的连接表、192 帧读出和最终权重，再交替计时，输出[每轮耗时](results/v0.3.1/timings.csv)和[汇总](results/v0.3.1/benchmark.json)。`network` 对预生成特征执行读、写、再读，`camera_and_network` 运行各版本完整的 `learn_frames`，`predict_only` 只调用原有预测接口。详见[测量结果和适用范围](PROJECT_PLAN.md)。

## v0.3 逐帧学习与视觉归巢

打开[离线报告](https://iamtian-zi.github.io/MushroomNet/results/v0.5/report.html)，拖动滑块查看每次写入前后的熟悉度。在右侧切换起点和朝向，勾选「全程」可查看未学习组离开巢区后的完整路径。例如，起点 10 的顺时针切向试验用了 157 步，逆时针切向用了 58 步。

运行以下命令可重新生成报告。相机、特征提取、控制器和实验脚本都在 Python 包内，运行实验无需 Node.js。`--frames` 逐帧打印分数，省略时只打印汇总。`--output` 指定输出目录，同名结果文件会覆盖。

~~~powershell
.\.venv\Scripts\python.exe -m mushroomnet.visual_homing --frames --no-adaptive-k --output results/v1.0-preview/fixed
~~~

1. [逐帧记录](results/v0.5/frames.csv)按两个半径、每圈 48 个位置、每个位置两个相反朝向的顺序记录 192 次更新。`side` 为 0 表示左，1 表示右。`before` 是学习前预测，`after` 用于核对写入效果。第 1 帧从 (0, 0) 变为 (1, 0)，第 2 帧从 (0.02, 0) 变为 (0.02, 1)。
2. [试验明细](results/v0.5/trials.csv)为每个起点与朝向各记录两行。`trained` 区分已学习和空记忆，`tangent` 为 +1 表示顺时针，−1 表示逆时针。两组采用相同的固定投影，归巢期间仅预测。每步转角为 1.5 ×（右分数 − 左分数），限制在 ±0.33 弧度内，每步前进 0.09。距离只用于判定是否到巢。
3. 在原型地图与种子 123 下，已学习组 **24/24** 到达半径 0.43 的巢区，中位数 35 步。未学习组 **0/24** 到达，全部直行 220 步。两组使用 `trial.js` 的步数限制，均不采用网页中距巢超过 5.5 的提前停止条件。

也可以逐帧调用生成器。每取得一条记录，模型就完成一次更新。需要从空记忆重新开始时请新建模型或调用 `clear_memory()`。

~~~python
from mushroomnet import MushroomBody
from mushroomnet.visual_homing import learn_frames

model = MushroomBody()
for f in learn_frames(model):
    print(f.frame, f.side, (f.left_before, f.right_before), (f.left_after, f.right_after))
~~~

## 快速示例

用单位连接表让第 i 个 KC 直接读取第 i 个输入。查询帧的三个活跃编号为 0、2、6，其中两个出现在左侧样本，一个出现在右侧样本。

~~~python
import numpy as np
import mushroomnet as mn

model = mn.MushroomBody(
    input_dim=8, kc_dim=8, fan_in=1, top_k=3, output_dim=2,
    wiring=np.arange(8).reshape(8, 1), adaptive_k=False,
)
left  = np.array([1, 0, 1, 0, 0, 1, 0, 0], dtype=np.float32)
right = np.array([0, 1, 0, 1, 0, 0, 1, 0], dtype=np.float32)
query = np.array([1, 0, 1, 0, 0, 0, 1, 0], dtype=np.float32)

print(model.predict(query))   # [0. 0.]
model.learn(left, 0)
model.learn(right, 1)
print(model.encode(query))    # [0 2 6]
print(model.predict(query))   # [0.66666667 0.33333333]
~~~

## 接口约定

- `MushroomBody()` 默认参数包括 `input_dim=750, kc_dim=5000, fan_in=10, top_k=50, output_dim=2, learning_rule="binary", seed=123, adaptive_k=True`。维度为正整数，`top_k <= kc_dim`。种子为 32 位无符号整数。
- 可选关键字 `wiring` 接受形状为 `(kc_dim, fan_in)` 的整数 NumPy 数组，编号从 0 到 `input_dim - 1`，允许重复。指定后忽略随机投影。内部按输入范围选择 16 或 32 位索引。
- 单帧 `x` 是形状为 `(input_dim,)` 的有限值 float32 或 float64 NumPy 数组，可使用非连续切片。投影按连接顺序用双精度求和。`encode(x)` 按得分降序返回 uint32 数组，同分时小编号优先。
- `learn(x, y)` 立即按所选规则写入标签，整数标签从 0 到 `output_dim - 1`。`predict(x)` 和 `evidence(x)` 返回 float64 数组。编码与预测只读。`clear_memory()` 重置突触、写入计数及衰减时钟，保留连接表。
- `model.wiring` 和 `model.weights` 分别返回 uint32 连接表和对应模式的权重副本。`stats()` 返回学习规则、保留率、写入次数 `samples_seen`、激活比例 `activation_ratio`、各通道有效非零证据的突触比例 `occupancy` 和 `storage_bytes`。`saturation` 仅适用于二值模式，其他模式为 `None`。字节数包含连接表、权重和衰减模式的写入序号，不含临时数组及对象开销。

## 验收与复现

在已激活的虚拟环境中运行以下命令。跨语言测试需要 Node.js，单独运行 C++ 测试无需 Python 和 Node.js。使用 Ninja 时可在 CMake 配置命令加上 `-G Ninja`。

~~~sh
cmake -S . -B build/native -DCMAKE_BUILD_TYPE=Release
cmake --build build/native --config Release
ctest --test-dir build/native -C Release --output-on-failure
python -m pip install pytest
python -m pytest -q
~~~

[C++ 测试](tests/test_core.cpp)覆盖手算样例、同分排序、重复连接、索引宽度和非法输入。[Python 测试](tests/test_api.py)检查数组形状、类型、标签、读写隔离和统计值。

[跨语言测试](tests/test_reference.py)运行原版 [model.js](tests/model.js)，核对连接表、192 帧相机特征、有序活跃编号、更新前后分数、首帧及最终权重、起点 01 的读出（左 22/50，右 44/50）以及 24 条归巢轨迹的每个位置。[归巢测试](tests/test_homing.py)另行检查空记忆直线路径、归巢过程中权重不变和结果导出。可运行 `node signals.js` 和 `node trial.js` 复测原型。
