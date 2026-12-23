# MushroomNet 1.1 API 与迁移指南

[English API guide](API.en.md)

## 第一个模型

在安装 MushroomNet的虚拟环境中运行以下代码，或在源码包根目录执行 `python examples/quickstart.py`。

```python
import numpy as np
import mushroomnet as mn

x = np.eye(4, dtype=np.float32)
y = np.array([0, 1, 0, 1])
model = mn.MushroomBody(4, kc_dim=128, fan_in=2, top_k=8, output_dim=2,
                        learning_rule="count", seed=123)
model.fit(x, y)
scores = model.predict_batch(x)
print(scores.argmax(axis=1).tolist())  # [0, 1, 0, 1]
```

这里检查的是训练样本回忆。评估泛化能力要另取测试集。输入特征的顺序、缩放和图像布局由使用者保持一致。

## 稳定范围

1.0沿用 0.9.5 的八个顶层导出，以及可选的 `mushroomnet.torch.MushroomLayer`。1.x 按向后兼容原则维护现有调用方式、默认值、输入输出形状和有序写入语义。新增可选参数须保留旧调用。移除或改变已有语义前先给出迁移说明和弃用警告，破坏性修改留到下一个主版本。精确签名见源码包 `tests/compat/api-0.9.5.json`，也可使用 `help(mn.MushroomBody)`。底层私有模块、C++ ABI、实验脚本、诊断字段与性能调度阈值不在此承诺内。

| 入口 | 输入与行为 |
|---|---|
| `MushroomBody(input_dim=750, kc_dim=5000, fan_in=10, top_k=50, output_dim=2, learning_rule="binary", seed=123, *, wiring=None, decay=None, adaptive_k=True, min_k=None, policy=None, topk_algorithm="auto")` | D 为 input_dim，C 为 output_dim。top_k 不超过 kc_dim。binary 记录是否见过，count 累计次数，decay 每次写入按系数衰减，默认 0.95。 |
| `encode(x)`、`predict(x)`、`predict_label(x)` | 单样本为长度 D 的有限 float32/float64 NumPy 数组。依次返回有序活跃下标、长度 C 的分数、整数标签或拒绝时的 None。同分时 KC 下标小者优先。 |
| `predict_batch(X, threads=0, simd=True)` | (N, D) 浮点矩阵返回 (N, C) float64，读取期间不要修改输入或写模型。CPU 可设 threads=1、simd=False 做串行对照。 |
| `predict_images(images)` | 支持 (N,H,W)、(N,C,H,W)、(N,H,W,C)，每张 D 个值，允许 uint8 或上述浮点数。按 C 顺序展平，不调整尺寸、通道或数值范围。 |
| `learn(x, y)`、`fit(X, y)`、`learn_batch(X, y)` | y 为从 0 到 C−1 的整数或形如 (N,) 的整数标签。批量写入也接受图像和 uint8。fit 追加训练并返回模型。learn_batch 返回每次写入前的 (N,C) 分数，后行能看见前行写入。 |
| `forward(x) → ForwardState` | 保留活跃下标与当时的 output、evidence 等快照。用 state.learn(y) 延后写入，用 state.read() 读取当前分数，复用已编码的 KC。 |
| `RejectionPolicy(min_familiarity, min_confidence)`、`Decision` | state.decide(policy) 返回含 label、reason、novelty、conflict、confidence 的决策。分数不保证是概率，默认阈值来自归巢任务。新任务宜用独立验证集校准。 |
| `Trainer(model, strategy="standard")` | fit 接受产生 (X, y) 批次的可迭代对象、PyTorch Dataset 或 DataLoader。可选 replay、balanced、hard、novelty、adaptive，或接收 ReplayInfo 并返回有限优先级的函数。trainer.history 记录 EpochStats。 |
| `load(path)`、`MushroomBody.from_bytes(data)` | 读取 save 或 to_bytes 写出的模型，包括投影、记忆、分组和拒识阈值。不包含 Trainer 回放缓存、外部数据和调用者的随机数状态。 |

二值分数表示熟悉度，计数和衰减分数为归一化占比。无证据返回全零，直接 argmax 会误报第 0 类。类型、形状或取值不合法通常引发 TypeError 或 ValueError。文件不存在时 load 引发 FileNotFoundError，损坏的存档引发 ValueError。仅加载可信来源的文件。

### v1.1 的 CPU 推理

使用原有的 `predict` 和 `predict_batch` 即可。对每个 KC 有 10 条连接的小型输入，CPU 可自动选择分块稀疏投影。只有所有特征都能用同一个二次幂精确缩放为范围内的整数时，才会用整数加法。其他输入保留双精度逐连接累加。无需改变输入、舍入、重新训练或转换存档。平分仍按较小的 KC 编号优先。

支持 AVX-512F、BW 和 POPCNT 的 x86-64 GCC/Clang 构建可在输入维度 ≤ 64、KC 数 ≥ 512 时并行计算 32 个 KC。其他机器也可使用通用整数实现或原有浮点路径。`predict_batch(X, threads=1, simd=False)` 可用来核对单线程浮点结果。`simd_available()` 保留原有的 AVX2 批处理检测语义，无法用它判断某次输入是否走了整数路径。

## 持续学习与迁移

```python
model.fit(x, y, group="route")
model.consolidate("route")
model.save("route.mnet")
restored = mn.load("route.mnet")
np.testing.assert_array_equal(restored.predict_batch(x), model.predict_batch(x))
restored.release("route")
restored.forget("route")
```

升级前用旧版 save 保留备份，升级后直接 load。0.9.5 存档无需转换。恢复到 CPU，融合 Top-K 策略重置为 auto。按需重新调用 `.to("cuda")` 并指定 `.topk_algorithm`。adaptive_k 默认开启，可设为 False 固定激活数量。融合后端可选 auto、radix、filter，filter 需要 top_k ≤ 64。CPU 和通用 PyTorch 后端不使用这项选择。last_topk_algorithm 可为 None。

## 可选 PyTorch 接口

基础导入不加载 torch。安装与设备匹配的 PyTorch 2 以上版本后运行以下代码。

```python
import torch
from mushroomnet.torch import MushroomLayer

layer = MushroomLayer(model)
batch = torch.from_numpy(x)
torch.testing.assert_close(layer(batch), torch.from_numpy(model.predict_batch(x)))
dataset = torch.utils.data.TensorDataset(batch, torch.from_numpy(y))
trainer = mn.Trainer(model, strategy="balanced")
trainer.fit(dataset, batch_size=2)
print(trainer.history[-1])
```

MushroomLayer 共享模型，显式学习，不提供反向梯度。输入张量与输出分数在同一设备。模型、层和训练器均可用 cpu()、cuda() 或 to(device) 迁移。需要 CUDA 版 PyTorch 和可用显卡，融合内核还需要匹配的 Linux CUDA 编译环境。用 model.stats() 检查实际后端。有序的记忆更新保留在原生 CPU 核心。
