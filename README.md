# MushroomNet

[Project homepage](https://iamtian-zi.github.io/MushroomNet/) · [简体中文](README.zh-CN.md) · [API guide](docs/API.en.md) · [Examples](examples/) · [PyPI](https://pypi.org/project/mushroomnet/) · [Contributing](CONTRIBUTING.md)

**Learn one labeled example at a time on a CPU.** MushroomNet’s [C++17 core](src/) updates a small set of associations immediately, without backpropagation or a growing collection of past inputs. Use the [Python API](python/mushroomnet/) or [C++ API](include/mushroomnet/mushroom_body.hpp) to learn after a prediction, save the model or forget a named group of observations.

**[v1.4.0](https://github.com/IamTian-Zi/MushroomNet/releases/tag/v1.4.0)** · [PyPI](https://pypi.org/project/mushroomnet/1.4.0/) · [Verified packages and hashes](results/1.4.0/README.md) · [Classification results](results/v1.4/README.md)

```sh
python -m pip install -U mushroomnet
```

## Learn in batches and reject unfamiliar inputs

With v1.4, you can append labeled examples with `partial_fit`, tune the rejection thresholds on separate validation data, and inspect the reason for each prediction. The CPU package only needs NumPy. PyTorch and OpenCV are optional.

In this [runnable example](examples/classification.py), classes 0–2 are known, 3 and 4 supply unknown validation samples, and class 5 first appears at inference.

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

`None` means the model abstained. `score` counts an abstention as a miss. Use `reject=False` with `score` or `predict_labels` for plain argmax. Existing `predict` and `predict_batch` still return scores. Calibration updates only the thresholds. Pass `apply=False` to preview them.

### What calibration changes

On Digits, we trained on 0–7 and held out separate samples of 8 and 9 for calibration and testing. The table shows the **count memory** across three splits. Correct accepts and rejections use all known test samples as their denominator. False accepts use unknown test samples.

| Policy | Correct accepts | Known rejected | Unknown accepted |
|---|---:|---:|---:|
| Original defaults | 26.41% | 73.59% | 0.19% |
| 1% calibration target | 52.25% | 47.64% | 1.13% |
| 5% calibration target | 71.86% | 27.68% | 8.10% |

Closed-set accuracy stayed at **93.31%**. The target constrains the calibration set only. [Compare all three memory rules](results/v1.4/README.md) or [reproduce the experiment](benchmarks/classification_v14.py).

Upgrading from 1.1? This release also includes [CPU batch optimizations](results/v1.1.2/README.md), [frame streams](results/v1.2/README.md), [keyframe selection](results/v1.3/README.md), [decay clocks](results/v1.3.1/README.md) and [dual memory](results/v1.3.2/README.md). See the [API guide](docs/API.en.md) for optional features.

## How the memory works

![MushroomNet projects 64 pixels onto 5,000 Kenyon cells. Of the 27 selected cells, 26 match class 7.](docs/assets/architecture.svg)

Each Kenyon cell sums ten fixed input connections. The model ranks the top 50, then adjusts how many to keep based on memory coverage. In this [Digits example](results/v1.1/README.md#diagram), 26 of 27 active cells match class 7. The score is a fraction of matches. Calling `learn(x, 7)` fills the one missing association in the highlighted row.

## Single-image inference in 1.1.0

On scikit-learn Digits, median CPU latency fell from 44.5 to **14.0 µs per image**. The new sparse projection was **3.18× as fast as 1.0.0** and **1.74× as fast as a small PyTorch MLP** in this single-image test. Both MushroomNet versions returned identical active cells and class scores.

| Single-threaded CPU | Median | P95 | Batch 256, per image | Top-1 accuracy |
| :--- | ---: | ---: | ---: | ---: |
| MushroomNet 1.1.0 | **14.0 µs** | **27.1 µs** | 10.06 µs | **92.13%** |
| MushroomNet 1.0.0 | 44.5 µs | 85.1 µs | 29.15 µs | **92.13%** |
| PyTorch 2.16 CPU MLP | 24.4 µs | 51.9 µs | **0.35 µs** | 90.65% |

We timed 10,800 calls per model on prepared 8 × 8 images on a Core i7-1160G7. The fast path requires features that scale exactly to bounded integers. The MLP had higher throughput at batch sizes 32 and 256. For random floating-point features, MushroomNet 1.1.0 took 5.7% longer per image than 1.0.0 at batch 256.

[Reproduce the comparison](benchmarks/cpu_v11.py) · [Raw measurements](results/v1.1/comparison.json) · [CPU API](docs/API.en.md)

## Online training and memory use in 1.0.0

In a separate Digits run, MushroomNet 1.0.0 trained **6.9× as fast** as a small PyTorch MLP and used **89% less process memory**. Both models saw the same 1,437 images in the same order, once, updating after every image. MushroomNet scored **1.48 percentage points higher** on the held-out images.

| Metric | MushroomNet 1.0.0 | PyTorch 2.16.0 CPU MLP |
| :--- | ---: | ---: |
| Training time for one pass | **55.3 ms** | 382.3 ms |
| Process working set after prediction | **33.3 MiB** | 303.7 MiB |
| Held-out top-1 accuracy | **92.13%** | 90.65% |
| Median prediction time per image | 30.6 µs | **20.2 µs** |
| Model arrays or weights and biases | 146.5 KiB | **37.5 KiB** |

MushroomNet writes directly to the active cells, with no backward pass or optimizer. Its CPU path needs only NumPy and the native core. In this earlier run, the MLP predicted faster and had smaller weights. The process figures include the runtime, libraries and data.

[Explore all five metrics](https://iamtian-zi.github.io/MushroomNet/?lang=en#compare) · [Run the comparison](https://github.com/IamTian-Zi/MushroomNet/blob/2baf2d0e3b1ef6062e70617bc26d5738664a5d87/evidence/compare.py) · [Raw measurements](https://iamtian-zi.github.io/MushroomNet/evidence/comparison.json)

<details>
<summary>Test setup, trade-offs and the separate release benchmark</summary>

We used a laptop Core i7-1160G7 on Windows 11. Each model ran in a fresh process for each of three stratified 80/20 splits (seeds 123, 456, 789). Training time and working set are medians across runs. We timed 10,800 predictions per model on prepared 8 × 8 images, using inference mode for PyTorch. Top-1 picked the lowest index on ties. Across the three 360-image tests, MushroomNet got 995 predictions right and the MLP got 979. Test sets can overlap.

The binary memory selects about 28 of 5,000 Kenyon cells per write. Its 150,000 bytes of wiring and associations stay fixed during ungrouped learning without replay. The single-threaded PyTorch MLP used 64 → 128 → 10 layers, ReLU, cross-entropy and SGD at 0.05. Results apply to this batch-size-one setup. Different batch sizes and training schedules can change the ranking.

The [separate release profile](results/1.0.0/README.md) measured 42.5 µs median prediction time, 74.5 µs at p95 and about 35 MiB for the worker. Counting all ties as errors gave 84.72% accuracy. A 1-NN classifier scored 98.98% on the same splits. [Reproduce the release profile](benchmarks/cpu_profile.py)

</details>

![MushroomNet — 24 recorded trajectories from the visual homing simulation](docs/assets/homing.svg)

In the [visual homing simulation](https://iamtian-zi.github.io/MushroomNet/#demo), learning 192 frames changed the outcome from **0/24 to 24/24** successful returns in the same scene.

The Python package uses [pybind11](bindings/module.cpp) to call the same CPU core. It requires NumPy and loads the optional PyTorch integration on demand.

## Install

```sh
python -m pip install mushroomnet
```

[Version 1.4.0 on PyPI](https://pypi.org/project/mushroomnet/1.4.0/) provides wheels for standard CPython 3.10–3.14 on Windows x64 and Linux x86-64 with glibc 2.31 or later.

<details>
<summary>Linux installation and version checks</summary>

Use an available CPython 3.10–3.14 interpreter with venv support. This example uses Python 3.12 and leaves system Python unchanged.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -U mushroomnet
python -c "import mushroomnet as mn; print(mn.__version__)"
```

If a mirror serves an older version, request the release directly with `python -m pip install --no-cache-dir --index-url https://pypi.org/simple mushroomnet==1.4.0`. If pip reports no matching distribution, check the Python version, `uname -m`, `getconf GNU_LIBC_VERSION` and any connection errors above that message. [Windows and Linux installation checks](results/1.4.0/README.md)

</details>

To build from this checkout, run `python -m pip install .` with a C++17 toolchain. See [build and test instructions](CONTRIBUTING.md). To try the library in a browser, [open in Colab](https://colab.research.google.com/github/IamTian-Zi/MushroomNet/blob/main/examples/MushroomNet.ipynb) or download [the notebook](examples/MushroomNet.ipynb). Run all cells in a new CPU runtime and disconnect when finished.

## Learn, recall, update

```python
import numpy as np
import mushroomnet as mn

x = np.eye(4, dtype=np.float32)
y = np.array([0, 1, 0, 1])
memory = mn.MushroomBody(input_dim=4, kc_dim=128, fan_in=2,
                         top_k=8, output_dim=2, learning_rule="count")

assert memory.predict_label(x[0]) is None
memory.fit(x, y)
scores = memory.predict_batch(x)
print(scores.argmax(axis=1).tolist())  # [0, 1, 0, 1]

frame = memory.forward(x[0])
frame.learn(1, group="corrections")
print(frame.output, frame.read())  # original scores, then current scores
memory.forget("corrections")
```

This checks recall on four training examples. Use held-out data to measure accuracy. A score is a memory response. When abstaining matters, use `predict_label` and handle `None` explicitly.

## Choose a memory rule

| Rule | What a write does | When to use it |
| --- | --- | --- |
| `binary` (default) | Marks the active cells as familiar for a label | A repeated observation should have limited influence |
| `count` | Increments the associated counts | Repeated observations should accumulate evidence |
| `decay` | Discounts older evidence with each write | Recent observations should matter more |

`adaptive_k=True` lets familiar inputs activate fewer cells. Set it to `False` for a fixed count. The separate `topk_algorithm` option controls how the fused CUDA backend finds candidates.

## Reproduce visual homing

```sh
python -m mushroomnet.visual_homing --output mn-demo
```

Open `mn-demo/report.html` to inspect trajectories and training frames. The plot above uses real paths from this **simulation**. Across 12 starting points and two initial headings per point, the trained controller reached the nest in 24 of 24 runs after 192 learning frames. An empty memory with the same wiring reached it in 0 of 24. This experiment measures navigation in one simulated scene.

Compare [trained and empty memory interactively](https://iamtian-zi.github.io/MushroomNet/#demo) or inspect the [full simulation report](https://iamtian-zi.github.io/MushroomNet/results/1.0.0/homing/report.html). The [trial records](results/1.0.0/homing/trials.csv) include the number of steps and final distance for every run.

## Explore the project

- [Python API and migration](docs/API.en.md) covers input shapes, ordered learning, rejection thresholds, named groups, checkpoints and device selection.
- [PyTorch example](examples/torch_dataset.py) uses a Dataset and a shared, non-differentiable memory head.
- [C++ example](examples/online.cpp) uses the standalone native library.
- [Release verification](results/1.4.0/README.md) records installation checks and platform limits. The [research log](PROJECT_PLAN.md) and [historical experiments](README.zh-CN.md) are in Chinese.

## Author and license

Created and maintained by [IamTian-Zi](https://github.com/IamTian-Zi). Contributions are welcome under the [Apache License 2.0](LICENSE).
