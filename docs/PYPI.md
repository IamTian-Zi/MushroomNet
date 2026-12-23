# MushroomNet

Created and maintained by [IamTian-Zi](https://github.com/IamTian-Zi).

[Project home](https://iamtian-zi.github.io/MushroomNet/) · [Source](https://github.com/IamTian-Zi/MushroomNet) · [API guide](https://github.com/IamTian-Zi/MushroomNet/blob/main/docs/API.en.md) · [Report an issue](https://github.com/IamTian-Zi/MushroomNet/issues)

Licensed under the [Apache License, Version 2.0](https://www.apache.org/licenses/LICENSE-2.0). A copy is included in the source archive and each wheel.

MushroomNet is a sparse associative memory for online classification. A fixed projection selects a small set of active Kenyon cells for each input. Learning updates their associations in input order. Choose binary familiarity, counts or exponentially decaying counts.

## One pass on a laptop CPU

A single binary memory with 5,000 Kenyon cells learns all ten digit labels in one pass. A label update changes only the selected associations. The model keeps a fixed table of connections and weights, so ungrouped training needs no growing archive of examples.

| Measure | Result on scikit-learn Digits (8 × 8) |
| --- | --- |
| Model arrays | **146.5 KiB** before and after 1,437 training images. The whole Python worker used about 35 MiB of resident memory. |
| CPU response | **42.5 µs median**, 74.5 µs at the 95th percentile, across 10,800 single-image calls on an Intel Core i7-1160G7 |
| Held-out top-1 accuracy | **92.13%** across three stratified 80/20 splits, with 360 test images per split |

Measured on Windows with 1.0.0rc2. The 1.0.0 release uses the same prediction and learning code. Timing starts with a prepared float32 vector. Top-1 uses argmax with the first label winning ties. Counting all ties as errors gives 84.72%. A 1-nearest-neighbor baseline scored 98.98% on the same splits. These results describe this dataset and machine.

[Reproduce the benchmark and inspect the raw timings](https://github.com/IamTian-Zi/MushroomNet/blob/main/results/1.0.0/README.md) or [compare trained and empty memory in the homing simulation](https://iamtian-zi.github.io/MushroomNet/#demo).

## Install

```sh
python -m pip install mushroomnet
```

Use standard CPython 3.10 or later and NumPy 1.23 or later. A matching wheel needs no compiler. Building the source distribution requires a C++17 compiler and CMake 3.18 or later. PyTorch is optional.

## Try it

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

This example recalls four training samples. Use held-out data to evaluate generalization. Scores are memory responses. Use `model.predict_label(x[0])` for a decision that may abstain. Calibrate thresholds for your task.

## Save and restore

```python
model.save("example.mnet")
restored = mn.load("example.mnet")
np.testing.assert_array_equal(restored.predict_batch(x), scores)
```

Image batches use `predict_images` with shape (N, H, W), (N, C, H, W) or (N, H, W, C). Match the training layout. Inputs are flattened without rescaling. The optional `torch` extra provides the dependencies for `from mushroomnet.torch import MushroomLayer`. The memory head uses explicit updates and does not propagate gradients. Fused CUDA acceleration requires a compatible Linux CUDA toolchain. The CPU path needs no GPU.
