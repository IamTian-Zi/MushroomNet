# MushroomNet 1.4 API 与迁移指南

[English API guide](API.en.md)

## v1.4 通用分类与拒识校准

下例用不同样本分别做教学、校准和测试。标签 0～2 为熟悉类，3、4 只用于校准陌生输入，5 只在最后一批出现。运行 `python examples/classification.py` 只需 NumPy 和 MushroomNet。

```python
import numpy as np
import mushroomnet as mn

rng = np.random.default_rng(42)
def sample(labels):
    return np.eye(6)[labels] + rng.normal(0, .22, (len(labels), 6))

m = mn.MushroomBody(6, kc_dim=512, fan_in=3, top_k=16,
                    output_dim=3, learning_rule="count")
y = np.tile([0, 1, 2], 30)
m.fit(sample(y), y)
m.partial_fit(sample(y[:6]), y[:6])
val, unknown = sample(y), sample([3, 4] * 50)
report = m.calibrate(val, y, unknown_data=unknown, target_fpr=.01)
print(report.policy, report.fpr, report.rejection_rate)
test = sample(y)
print(m.score(test, y), m.score(test, y, reject=False))
mixed = sample([0, 1, 2, 5])
print(m.predict_labels(mixed))
print([d.reason for d in m.decide_batch(mixed)])
```

- `partial_fit(x, y, group=...)` 和原有 `fit` 一样按顺序追加记忆，返回模型本身。需要重新训练时先调用 `clear_memory()`。标签是从 0 开始的整数，类别总数在构造时固定。
- `predict_labels(x)` 返回一维对象数组，接受时为整数，拒识时为 `None`。单样本仍用 `predict_label(x)`。`score(x, y)` 用正确且接受的样本数除以全部已知样本数。两者均可设 `reject=False` 使用最高分，此时返回的标签数组为整数，同分或无证据时选最小下标。原有 `predict` 和 `predict_batch` 仍返回分数。
- `decide_batch(x, policy=None)` 按输入顺序返回 `list[Decision]`，包括标签、原因、新颖度、冲突度和置信度。传入临时策略不修改模型。批量读出支持 `threads`、`simd`。上述新增批量接口接受形状为 (N,D) 的特征或按 C 顺序展平的三、四维图像数组，支持 uint8、float32、float64，不自动缩放。
- `calibrate(x, y, unknown_data=..., target_fpr=.01, apply=True)` 需要非空的带标签熟悉验证集和独立的陌生验证集。预处理必须与训练一致。校准不写入记忆，不推进衰减。默认替换策略并随模型保存。已创建的前向状态保留原策略。用 `apply=False` 预览，再通过 `decide_batch(x, policy=report.policy)` 试用。继续学习或改变输入分布后应重新验证。
- 在陌生验证集接受比例不超过目标的前提下，优先最大化正确接受数，再依次最小化熟悉样本误分类数、陌生误报数。无证据和并列仍然拒识。若两个阈值都为 1 仍无法满足目标，抛出 `ValueError` 且保持原策略。全拒识也可能是可行最优解，请检查 `report.accuracy`、`report.rejection_rate`、`report.fpr` 和样本计数。验证集约束不保证独立测试或部署时的误报率。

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

## v1.3.2 双层记忆与时序确认

两项均需显式开启。可只将原来的模型换成 `DualMemory`，也可只给 `FrameProcessor` 或 `VideoStream` 传 `temporal`。下例用同一组特征模拟两次带标签观察和随后三次无标签识别。实际输入 BGR 图片时去掉 `transform=lambda x: x`。

```python
import numpy as np
from mushroomnet import MushroomBody, RejectionPolicy
from mushroomnet.stream import DualMemory, FrameProcessor, KeyframePolicy, TemporalPolicy

short = MushroomBody(learning_rule="decay", decay_mode="time",
                     decay=0.5 ** (1/4), policy=RejectionPolicy(.78, .58))
memory = DualMemory(short, half_life_s=120, confirm_after_s=1, capacity=256)
processor = FrameProcessor(memory, transform=lambda x: x,
                           keyframes=KeyframePolicy(refresh_after_s=4),
                           temporal=TemporalPolicy(confirmations=3, max_gap_s=.2))
features = np.ones(750, dtype=np.float32)
for t in (0, 4):
    r = processor.process(features, timestamp_ns=t*10**9, label=0)
assert r.memory_event == "promoted"
for i in range(3):
    r = processor.process(features, timestamp_ns=20*10**9 + i*20_000_000)
    print(r.instant.label, r.decision.label, r.decision.reason)
assert r.decision.label == 0
```

- 短期层必须使用 `decay_mode="time"`。长期层复用本次前向的有序 KC，保存稀疏编号和标签，不保存画面。默认要求同标签同组的两次成功写入间隔 1～60 秒，KC 集合余弦相似度至少 0.7。再次确认会用新图样刷新。候选与长期层各最多 256 条，满时按最近一次写入的先后淘汰最旧条目。长期半衰期必须大于短期半衰期。
- 只有传给处理器的有效标签且 `write_reason == "written"` 才训练双层。`memory_event` 可为 `candidate`、`waiting`、`promoted`、`refreshed` 或 `None`。短时间的重复画面、无标签帧、限速和去重跳过的帧不会直接巩固。使用去重时可指定 `refresh_after_s`，允许后续标签重新确认。
- `r.state` 是写入前的短期状态，直接调用其 `learn` 只写短期层。`r.long_scores` 是每个标签的最大衰减匹配值。长期层使用独立的 `policy`，默认最低匹配 0.42、最低领先幅度 0.25。只有一层接受则采用该层，两层接受却标签相反时拒识并返回 `layer_conflict`。两层均接受同一标签时取置信度较高的决定。匹配值和置信度都不是概率。
- `r.instant` 是单帧合并决定。最终使用 `r.decision`。默认的 `TemporalPolicy()` 需要三个不同时间点连续接受相同标签，等待时返回 `pending`。拒识、切换标签或相邻处理帧间隔超过 0.2 秒会打断连续确认。仅对实际处理的帧计数。切换场景时调用 `processor.reset_history()`。不启用时序时直接返回单帧结果。
- `memory.stats()` 查看候选和正式图样数量。通过 `memory.forget(group)`、`memory.clear_memory()` 和 `memory.advance_decay(seconds=...)` 操作双层。不要绕过包装器直接清空短期层。外部改动后重置处理器历史。用 `memory.save("route.mnd")` 和 `DualMemory.load("route.mnd")` 存取双层，保留候选、时钟与模型参数。新处理器从空的时序、筛选历史开始。文件采用独立的 MND1 格式，旧版单层模型仍使用原有接口。

### 可选的多样本复核与遮挡恢复

下面是仿真对照使用的配置，接收 BGR 图片。先在多次经过同一地标时提供真实标签，随后用无标签画面推理。请用实际航线单独校准参数。

```python
from mushroomnet import MushroomBody, RejectionPolicy
from mushroomnet.stream import DualMemory, FrameProcessor, KeyframePolicy, TemporalPolicy

short = MushroomBody(learning_rule="decay", decay_mode="time",
                     decay=0.5 ** .25, policy=RejectionPolicy(.78, .58))
memory = DualMemory(short, policy=RejectionPolicy(.20, .08), min_projection=.975)
processor = FrameProcessor(memory, keyframes=KeyframePolicy(),
                           temporal=TemporalPolicy(confirmations=2, max_misses=2))
```

- `min_projection` 默认为 `None`。开启后，单帧判断先选出候选标签，再检查当前特征在该标签已巩固样本所张成的线性子空间中的投影长度与原长度之比。低于阈值、特征全零或该方向尚无巩固样本时，候选被拒，原因是 `unverified`。即使短期层接受也要复核。查看 `r.projection` 可见分数，未进入复核时为 `None`。分数不是概率。样本接近覆盖整个输入空间时，复核会失去区分能力。
- `max_misses` 默认为 0。设为 2 时，已经确认的方向最多允许连续两次拒识，期间始终不输出方向。再次通过同向复核可立即恢复。新方向要重新确认，层间冲突立即清空历史。时间限制从上次接受算起，仍受 `max_gap_s` 约束。切换路线请重置历史。
- 开启复核后使用 MND2 存档，为每条已巩固记忆额外保存一份有符号 8 位量化的输入特征。若特征包含敏感信息，存档也要按敏感数据处理。加载时重建每个标签的正交基。刷新、淘汰或遗忘会让相关缓存失效，下一次复核可能更慢。未开启时仍使用 MND1，旧文件可直接加载。旧文件缺少特征，开启复核需要重新提供带标签样本。

### 可选局部视觉记忆

安装 `mushroomnet[video]`。下面的处理器接收灰度或 HWC 格式 BGR 图像，类型为 uint8 或 [0, 1] 内的 float32 / float64。带标签画面在预测后教学。相同静态画面开启去重后可用 `refresh_after_s` 允许稍后再次写入，实拍对照则在每段教学录像开始时重置去重历史。

```python
from mushroomnet import MushroomBody, RejectionPolicy
from mushroomnet.stream import DualMemory, FrameProcessor, KeyframePolicy, LocalPolicy, TemporalPolicy

short = MushroomBody(output_dim=4, learning_rule="decay", decay_mode="time",
                     decay=.5**.25, policy=RejectionPolicy(.78, .58))
memory = DualMemory(short, policy=RejectionPolicy(.20, .08), min_projection=.975,
                    local=LocalPolicy(max_points=160, min_inliers=8, min_margin=3))
processor = FrameProcessor(memory, keyframes=KeyframePolicy(refresh_after_s=4),
                           temporal=TemporalPolicy(2, max_misses=2))
```

使用 `processor.process(frame, timestamp_ns=t, label=place_id)` 教学，识别时省略标签。也可将同一个 `memory` 传给 `VideoStream`。只有成功写入并晋升或刷新的长期图样才会记录局部特征。使用自定义 `transform` 时，局部编码器读取变换前的图像，不能直接传入 750 维特征。

- 默认 `local=None`，不提取局部特征。开启时先将原图缩放到 384×216，使用 ORB 提取关键点和描述符。匹配按单条长期图样独立估计平移、旋转和统一缩放，要求至少跨两个网格区域。不同图样的零散匹配不能拼成一次确认。
- `r.local_scores` 是每个标签的最高有效内点数，随对应图样一起衰减。达到最小内点数且领先次名足够多时，可以补充整图拒识，`r.instant.reason` 为 `local_match`。整图与局部均接受却标签不同则返回 `local_conflict`。长短期本身冲突仍拒识。输出使用时序确认后的 `r.decision`。
- 通过 `memory.save(path)` 与 `DualMemory.load(path)` 保存、加载 MND3。局部点随图样更新、淘汰或遗忘，存档含可识别的衍生视觉特征。旧版 MND1、MND2 仍可读，无法从旧存档恢复未保存的局部点。分类标签、分组、容量与时钟沿用双层模型。局部计算成本随模板数和关键点数增加。

### 按需局部匹配与多视角强化训练

使用上节的导入和短期模型。以下两个选项可以独立开启。原有 `LocalPolicy()` 仍逐帧运行局部匹配。

```python
policy = LocalPolicy(on_demand=True, multiview=True, retry_frames=0)
memory = DualMemory(short, local=policy, min_projection=.975,
                    policy=RejectionPolicy(.20, .08))
processor = FrameProcessor(memory, keyframes=KeyframePolicy(refresh_after_s=4),
                           temporal=TemporalPolicy(2, max_misses=2))
```

- `on_demand=True` 时，整图通过投影复核（如果已启用）且置信度达到 `min_global_confidence`（默认 0.25）时直接使用整图判断。两层冲突时仍拒识。低置信或陌生画面仍进行局部匹配。无标签帧走整图路径时跳过 ORB 提取。带标签帧会提取局部点，保证教学材料完整。跳过时不能检测潜在的局部冲突，若必须每帧核对两路证据，请保留默认配置。
- `retry_frames=0` 默认不延迟复查。只在按需模式下，设为 3 可在上次拒识且所有局部分数为零时最多跳过 3 帧。与锚点的特征差异须不超过锚点范数的 8%，间隔不超过 150 毫秒。跳过时仍拒识，绝不沿用先前预测。代价是可能漏识短时出现的地点。切换录像或在外部修改模型后请调用 `processor.reset_history()`。
- `r.local_reason` 为 `matched` 时表示执行过匹配，不代表已接受。其他取值为 `global`、`conflict` 或 `stable_miss`。没有开启局部功能时为 `None`。跳过匹配时 `local_scores` 为空。最终结果取 `r.decision`。
- `multiview=True` 在带标签样本晋升或刷新时，额外提取四个压缩和旋转视图的局部描述符，坐标映射回原图，最多追加 `max_points` 个点。先检查真实教学图样。整图拒识、原始局部证据不足但存在几何支持时，再对有支持的图样尝试扩充后的点集。原始局部强匹配不会被替换。已有图样无几何支持时无法单靠合成点认出地点。
- 这是有监督的局部特征增强，不额外推进衰减时钟或重复写入 KC，不使用动作奖励。真实重访时仍应传入不同视角画面和地点标签。旧 MND3 存档可加载。带新选项的存档需要本轮实现。

### 真实多视角教学、视野重叠匹配与异步解码

示例用两张人工确认属于地点 0 的 BGR 图像作为真实视角，随后按顺序识别 JPEG 字节流。可在已训练的双层记忆上调用同一接口。仅运行示例时，短期记忆为空，识别依靠显式教学的局部点。

```python
import cv2
import numpy as np
from mushroomnet import MushroomBody
from mushroomnet.stream import DualMemory, LocalPolicy, TemporalPolicy, VideoStream

def decode_jpeg(packet):
    image = cv2.imdecode(np.frombuffer(packet, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("invalid JPEG")
    return cv2.resize(image, (640, 360), interpolation=cv2.INTER_AREA)

def recognize(view_a, view_b, packets):
    short = MushroomBody(output_dim=4, learning_rule="decay",
                         decay_mode="time", decay=.5**.25)
    memory = DualMemory(short, local=LocalPolicy(on_demand=True,
                        views_per_label=2, match_overlap=True))
    for name, image in (("north", view_a), ("east", view_b)):
        if not memory.teach_view(image, 0, view_id=name, group="route"):
            raise ValueError("insufficient texture")
    with VideoStream(memory, packets, fps=29.97, latest=False, prefetch=3,
                     decoder=decode_jpeg, decode_workers=2,
                     temporal=TemporalPolicy(2, max_misses=2)) as stream:
        return [(r.index, r.decision.label, r.latency_ms) for r in stream]
```

- `views_per_label` 默认为 0，按类别最多存 64 张真实视角。相同标签、分组和非空 `view_id` 覆盖刷新，满额时替换该类最早写入的视角。请只提交可靠的教学标签。局部点不足时返回 `False`，保留旧视角。查看 `memory.view_count`。用 `memory.forget("route")` 移除该组，返回值只统计原短期写入。视角遵循长期半衰期，随模型保存、加载和清空。教学不写 KC，也不推进模型时钟。外部教学后请重置现有处理器的时序历史。
- `match_overlap=True` 允许用仿射变换估计两幅图的共同区域。原有局部证据达不到阈值且整图拒识时，才使用真实视角和补充匹配分数。冲突仍拒识。区域比例是图像几何估计，不能当作相机姿态或地理重叠真值。与 `multiview` 的合成增强相互独立，均默认关闭。
- 默认 `latest=True` 的后台读取只保留最新待处理帧。`latest=False` 时默认同步读取，设 `prefetch=1..256` 可启用有界先进先出队列，满时等候消费者。上游设备仍可能丢帧。视频文件可直接传路径和 `prefetch`，OpenCV 顺序读取视频，和推理并行。
- `decoder` 对可迭代源的每个元素或视频已读出的画面执行转换，返回独立的 NumPy 图像。使用多个解码线程时，输入为字节或数组，回调必须线程安全，线程数不超过 32 和预取槽数。只有消费者按源序号执行模型推理和学习。固定帧率下衰减按源时间推进，`max_fps` 仍按消费时钟限速。`latency_ms` 从计划到达计到决策结束，包含排队。正常读完后用 `stream.dropped` 查询覆盖数，另查 `stream.rate_limited`。提前退出用上下文管理器释放资源。

## v1.3.1 选择衰减时钟

在 `learning_rule="decay"` 下，原有证据经过 Δ 个单位后乘以 `decay ** Δ`，新写入再加一。未指定时保留系数为 0.95。希望半衰期为 H 个单位，可取 `decay=0.5 ** (1/H)`。

| decay_mode | 计量单位 | 何时推进 |
|---|---|---|
| `"writes"`（默认） | 一次成功写入 | 写入时推进。旧版行为不变 |
| `"frames"` | 一张输入图片 | 处理器收到新帧时推进，含未标注、去重、限速跳过和源帧号中间被覆盖的图片 |
| `"time"` | 一秒 | 按两次输入之间的时间差推进，使用纳秒计时，支持不等间隔 |

```python
import numpy as np
from mushroomnet import MushroomBody
from mushroomnet.stream import FrameProcessor, KeyframePolicy

model = MushroomBody(learning_rule="decay", decay_mode="time",
                     decay=0.5 ** (1 / 4))  # 四秒半衰期示例
p = FrameProcessor(model, transform=lambda x: x,
                   keyframes=KeyframePolicy(refresh_after_s=4))
features = np.ones(750, dtype=np.float32)
p.process(features, label=0, timestamp_ns=0)
result = p.process(features, timestamp_ns=4_000_000_000)
np.testing.assert_allclose(result.state.evidence[0], 0.5, rtol=1e-14)
```

实时时钟在新输入到达时结算。单张回调用单调时钟或传入的 `timestamp_ns`，第一张为起点。摄像头按成功读取时间，定速回放按帧号和回放帧率，无额外限速的视频文件按标称帧率。变帧率或有精确采集时间时请通过 `FrameProcessor` 传时间戳。设备内部丢失的帧没有源编号，无法计入帧数。

直接调用 `forward`、`predict`、`learn` 和批量接口不会隐式推进帧数或时间。无需流处理器时，在每个时间点的操作之前调用 `model.advance_decay(frames=1)` 或 `model.advance_decay(seconds=0.25)`，单位须与模式匹配。不要对流处理器已计入的间隔重复推进。读取 `model.stats()["decay_ticks"]` 获取写入数、输入帧数或纳秒数。巩固组的证据暂停衰减。`clear_memory()` 将时钟清零。

存档保留累计时钟、模式与突触时间戳。新建处理器不会自动扣除离线时间，需要计入断流时间时手动补一次间隔。默认写入模式仍使用旧版格式，帧数与时间模式使用 MNET 2，须用 1.3.1 或更高版本加载。

启用去重时，`refresh_after_s` 可让过期的筛选记录失效。只有再次收到带标签的画面才可能补写，仍受写入频率限制。默认不设期限。保留比例与归一化方向分数是不同指标。应同时检查原始证据、已知接受且正确率与陌生误报率，另用验证数据确定半衰期和拒识阈值。

## v1.3 单张图片、限速与记忆去重

无人机回调每次提供一张图片即可。整个航段复用一个处理器。摄像头、图片序列和无声视频都可以提供训练画面，教学标签要与原始帧号对齐。没有标签时只预测。

```python
from mushroomnet import MushroomBody
from mushroomnet.stream import FrameProcessor, KeyframePolicy

processor = FrameProcessor(MushroomBody(), max_fps=30, max_write_fps=10,
                           keyframes=KeyframePolicy())

def on_image(bgr_image, side=None):
    result = processor.process(bgr_image, label=side)
    if result is None:
        return  # 限速跳过，未进行图像预处理、推理或学习
    print(result.index, result.decision.label, result.write_reason, result.total_ms)
```

- `max_fps` 限制处理启动频率，`max_write_fps` 只限制有标签帧的写入机会。二者均默认为 `None`，设为正数后按相邻启动时间的最短间隔执行。首帧立即处理，抖动或过载会使实测速率低于上限。输入过密本身不会改变模型对同一帧的计算。限速可能错过短暂出现的场景。
- `process(image, timestamp_ns=..., label=..., group=...)` 可传非负、单调不减的纳秒时间戳，用来按源时间轴离线抽样，例如 `round(i * 1e9 / 120)`。同一个处理器应始终使用同一时钟。省略时使用本机单调时钟，适合限制实际计算频率。用户时间戳用于限速、筛选和按时间衰减，不影响耗时测量。处理器供单个线程按顺序使用。
- 启用 `KeyframePolicy(min_change=0.12, history=32, overlap=0.8)` 后，先与上次成功写入的同组同标签特征比较。差向量的 L2 范数除以两个向量较大的 L2 范数，小于阈值就跳过。两个零向量视为相同。接着在最近 32 次成功写入里检查同组同标签的 KC 集合，交集大小达到较小集合的 80% 就视为重复。标签或组不同的记录不会互相去重。设置 `min_change=0` 或 `history=0` 分别关闭两项。默认 `keyframes=None`，保留已有逐帧学习行为。
- `write_reason` 可为 `unlabeled`、`write_limit`、`similar`、`duplicate`、`written`。分数和拒识均在写入前计算，`total_ms` 还包含筛选和写入。传了标签就不用再调用 `state.learn`。查看 `processor.write_counts` 和 `processor.rate_limited` 分别统计写入决策和推理前跳过的帧。历史仅保留一个参考向量与有限个激活集合，不随模型存档。外部遗忘、清空记忆或切换航线后调用 `reset_history()`，它不会重置频率限制、统计或模型。
- 默认的按写入衰减模式仅在成功写入时推进时钟。大量跳过会延长以帧数计的记忆寿命，应在独立场景上重新检查拒识阈值。

从无声视频训练时，`labels[i]` 提供原始第 i 帧的标签，不确定的帧可填 `None`。完整回放推荐 `latest=False, fps=0`。例如：

```python
from mushroomnet.stream import VideoStream

def teach_video(model, path, labels):
    with VideoStream(model, path, labels=labels, group="route-1",
                     latest=False, fps=0, keyframes=KeyframePolicy()) as stream:
        for result in stream:
            pass
    return stream.processor.write_counts
```

`VideoStream` 也接受 `max_fps` 和 `max_write_fps`，它们按实际消费时间工作，而 `fps` 控制输入回放节奏。读取和解码仍然发生。正常结束时 `received == processed + dropped + rate_limited`，限速跳过与缓冲覆盖分开统计。

## v1.2 实时视频流

在 1.2.0 环境安装可选的 `mushroomnet[video]`。若已安装可用的 OpenCV，直接复用现有的 `cv2` 即可。普通模型及自定义特征流只需要 NumPy。导入视频模块不会自动加载 PyTorch 或 OpenCV。

```python
from mushroomnet import MushroomBody
from mushroomnet.stream import VideoStream

memory = MushroomBody()  # 也可用 mushroomnet.load 读取同一预处理方式训练的模型
with VideoStream(memory, "flight.avi") as stream:  # 本机摄像头用整数 0
    for frame in stream:
        if frame.index % 30 == 0:
            print(frame.index, frame.decision.label, frame.decision.reason,
                  frame.state.output, round(frame.latency_ms, 2))
print(stream.processed, stream.dropped, stream.drop_rate)
```

空模型会拒识。每帧先读取记忆，默认不写入。有可靠标签时，在循环内调用 `frame.state.learn(labels[frame.index])`，直接复用当前有序 KC。帧号从 0 开始，实时模式可能跳号。学习时需要每个标签都生效，可用 `latest=False, fps=0` 完整顺序回放。避免多个线程同时写同一个模型，提前退出时用 `with` 释放资源。

- `VideoStream(model, source, *, fps=None, latest=True, transform=sobel_features)` 接受摄像头编号、视频路径或逐帧产生 NumPy 数组、PyTorch 张量的可迭代对象。文件默认按标称帧率回放，摄像头和迭代器默认跟随输入。正数设置回放帧率，0 关闭额外限速。无节拍的内存数组会被迅速读完，想逐帧查看可设 `latest=False`。实时网络源自行控制节拍时请用 `fps=0`。
- 默认只保留一个待处理帧。读入线程不访问模型。完整模式在调用线程按需读取。未开启限速且正常读完时 `received == processed + dropped`。丢帧率为被覆盖的帧数除以成功读取的帧数，无法统计设备或驱动内部丢帧。摄像头读取失败会抛出异常。视频文件成功读取首帧后，OpenCV 返回失败按流结束处理，无法可靠区分截断与正常结束。关闭时正在阻塞的读取需要等后端返回后才能释放。
- 默认预处理将灰度或 HWC/BGR 图像缩至 32×27，灰度化、平滑、计算 Sobel 幅值并去除边缘，返回 750 维 float32。uint8 除以 255，float32/64 保持原量级。RGB/CHW 张量可传 `transform=lambda x: sobel_features(x, color="rgb", layout="chw")`，需先从 `mushroomnet.stream` 导入该函数。张量会脱离梯度图并转至 CPU。自定义函数接收 NumPy 帧，返回与模型输入长度匹配的浮点向量，预提取特征用 `transform=lambda x: x`。训练和推理应使用同一变换。
- 每帧给出单调时钟纳秒时间戳。依次为 `scheduled_ns`、`read_started_ns`、`ready_ns`、`started_ns`、`encoded_ns`（预处理完成）、`predicted_ns`（前向完成）、`finished_ns`（拒识完成）。`model_ms` 只计前向，`processing_ms` 含预处理、前向及拒识，`latency_ms` 从计划送帧计至拒识完成，无节拍时从开始读取计。设备内部曝光与缓存、后续学习或控制执行不在该指标内。

## 稳定范围

1.0沿用 0.9.5 的八个顶层导出，以及可选的 `mushroomnet.torch.MushroomLayer`。1.x 按向后兼容原则维护现有调用方式、默认值、输入输出形状和有序写入语义。新增可选参数须保留旧调用。移除或改变已有语义前先给出迁移说明和弃用警告，破坏性修改留到下一个主版本。精确签名见源码包 `tests/compat/api-0.9.5.json`，也可使用 `help(mn.MushroomBody)`。底层私有模块、C++ ABI、实验脚本、诊断字段与性能调度阈值不在此承诺内。

| 入口 | 输入与行为 |
|---|---|
| `MushroomBody(input_dim=750, kc_dim=5000, fan_in=10, top_k=50, output_dim=2, learning_rule="binary", seed=123, *, wiring=None, decay=None, adaptive_k=True, min_k=None, policy=None, topk_algorithm="auto", decay_mode="writes")` | D 为 input_dim，C 为 output_dim。top_k 不超过 kc_dim。binary 记录是否见过，count 累计次数，decay 按所选时钟衰减，默认每次写入保留 0.95。 |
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

### v1.1.1 批量预测实验

满足上述 AVX-512 条件且 KC 数不超过 8,192、K 不超过 64 时，`predict_batch` 可让两行输入共享一次连接索引读取。各行独立筛选和排序，保持同分时编号小的 KC 优先。普通浮点组、未配对的尾行或不符合条件的配置仍可走旧路径。每个使用配对算法的工作线程临时使用 32 KiB 分数缓冲。自动线程调度会对符合条件的首组输入减少线程启动次数，显式的 `threads` 参数优先。

单张 `predict` 和在线 `learn_batch` 仍按原顺序处理。`predict_batch(X, threads=1, simd=False)` 可核对串行结果。无需重新训练或转换已有存档。

### v1.1.2 普通浮点输入

沿用 `predict` 和 `predict_batch`。普通浮点输入不需要量化，float32 和 float64 都按原连接顺序用双精度累加。每行先从 128 组互不重叠的 KC 计算分数下界，只淘汰严格低于下界的细胞。得分相同时，小编号优先。八行路径中如果某行候选超过 96 个，该行改用原有堆算法，保留所有可能胜出的候选。

适用范围为特征维度 ≤ 1,024、每个 KC 有 10 条连接、1,024～8,192 个 KC 和 K ≤ 64。支持的 GCC/Clang x86 构建可用 AVX2 一次处理四行，支持 AVX-512F 和 POPCNT 的相应 x86-64 构建还可一次处理八行。整数快速路径仍优先处理符合条件的输入组。模型结构、权重、存档和在线学习顺序不变。

分数缓冲按工作线程临时分配。5,000 个 KC 时，四行需要约 156 KiB，八行约 313 KiB，另有输入重排和候选缓冲。内存紧张时可指定 `threads=1`，或用 `simd=False` 关闭批量向量化。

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
