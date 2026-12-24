# MushroomNet

Created and maintained by [IamTian-Zi](https://github.com/IamTian-Zi).

[Project home](https://iamtian-zi.github.io/MushroomNet/) · [Source](https://github.com/IamTian-Zi/MushroomNet) · [API guide](https://github.com/IamTian-Zi/MushroomNet/blob/main/docs/API.en.md) · [Report an issue](https://github.com/IamTian-Zi/MushroomNet/issues)

Licensed under the [Apache License, Version 2.0](https://www.apache.org/licenses/LICENSE-2.0). A copy is included in the source archive and each wheel.

MushroomNet is a sparse associative memory for online classification. A fixed projection selects a small set of active Kenyon cells for each input. Learning updates their associations in input order. Choose binary familiarity, counts or exponentially decaying counts.

## Classification in 1.4

Append batches with `partial_fit`, read class IDs or abstentions with `predict_labels`, and inspect individual reasons with `decide_batch`. Use `score(X, y, reject=False)` for closed-set accuracy. Call `model.calibrate(X_val, y_val, unknown_data=X_unknown, target_fpr=.01)` with separate validation data to update the rejection policy. The target bounds false accepts on that validation set only. Test on independent data before deployment.

## One pass on a laptop CPU

A single binary memory with 5,000 Kenyon cells learns all ten digit labels in one pass. A label update changes only the selected associations. The model keeps a fixed table of connections and weights, so ungrouped training needs no growing archive of examples.

| Measure | Result on scikit-learn Digits (8 × 8) |
| --- | --- |
| Model arrays | **146.5 KiB** before and after 1,437 training images. This excludes interpreter and temporary memory. |
| CPU response | **14.0 µs median**, 27.1 µs at the 95th percentile, across 10,800 single-image calls on an Intel Core i7-1160G7 |
| Held-out top-1 accuracy | **92.13%** across three stratified 80/20 splits, with 360 test images per split |

On Windows, single-image prediction was **3.18× faster**. Median latency fell from 44.5 µs in 1.0.0 to 14.0 µs in 1.1.0. Both versions selected the same ordered cells and returned identical scores. A single-threaded PyTorch MLP took 24.4 µs per image and achieved 90.65% accuracy. The MLP had higher throughput at batch sizes 32 and 256.

Timing starts with a prepared float32 vector. The fast path benefits inputs such as Digits that can be scaled to integers exactly. Performance varies with CPU and input distribution. Top-1 uses argmax with the first label winning ties. Counting all ties as errors gives 84.72%. A 1-nearest-neighbor baseline scored 98.98% on the same splits.

[Reproduce the benchmark and inspect the raw timings](https://github.com/IamTian-Zi/MushroomNet/blob/main/results/v1.1/README.md) or [compare trained and empty memory in the homing simulation](https://iamtian-zi.github.io/MushroomNet/#demo).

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
