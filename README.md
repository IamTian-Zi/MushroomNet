# MushroomNet

[Project homepage](https://iamtian-zi.github.io/MushroomNet/) · [简体中文](README.zh-CN.md) · [API guide](docs/API.en.md) · [Examples](examples/) · [TestPyPI](https://test.pypi.org/project/mushroomnet/1.0.0rc2/) · [Contributing](CONTRIBUTING.md)

![MushroomNet — 24 recorded trajectories from the visual homing simulation](docs/assets/homing.svg)

MushroomNet learns from a stream of labeled feature vectors or images. A fixed, sparse projection selects a few active **Kenyon cells** for each input. Learning changes the associations between those cells and the output classes. You can predict immediately after a single update, revisit an earlier prediction, or remove a group of observations.

The C++17 core runs on the CPU. Python needs NumPy. PyTorch integration is optional and loads on demand.

## Install the preview

Version **1.0.0rc2** is available on **TestPyPI**. Use a fresh virtual environment with standard CPython 3.10–3.14 on Windows x64 or Linux x86-64 with glibc 2.31 or later. Install NumPy separately so the test index supplies only MushroomNet.

```sh
python -m pip install "numpy>=1.23"
python -m pip install --index-url https://test.pypi.org/simple/ --only-binary=:all: --no-deps "mushroomnet==1.0.0rc2"
```

For a source build from this checkout, run `python -m pip install .` with a C++17 toolchain. See [build and test instructions](CONTRIBUTING.md). To try the library in a browser, [open in Colab](https://colab.research.google.com/github/IamTian-Zi/MushroomNet/blob/main/examples/MushroomNet.ipynb) or download [the notebook](examples/MushroomNet.ipynb). Run all cells in a new CPU runtime and disconnect when finished.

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

Compare [trained and empty memory interactively](https://iamtian-zi.github.io/MushroomNet/#demo) or open [docs/index.html](docs/index.html) locally. The [trial records](results/1.0.0rc2/homing/trials.csv) include the number of steps and final distance for every run.

## Explore the project

- [Python API and migration](docs/API.en.md) covers input shapes, ordered learning, rejection thresholds, named groups, checkpoints and device selection.
- [PyTorch example](examples/torch_dataset.py) uses a Dataset and a shared, non-differentiable memory head.
- [C++ example](examples/online.cpp) uses the standalone native library.
- [Release verification](results/1.0.0rc2/README.md) records installation checks and platform limits. The [research log](PROJECT_PLAN.md) and [historical experiments](README.zh-CN.md) are in Chinese.

## Author and license

Created and maintained by [IamTian-Zi](https://github.com/IamTian-Zi). Contributions are welcome under the [Apache License 2.0](LICENSE).
