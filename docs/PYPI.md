# MushroomNet

Created and maintained by [IamTian-Zi](https://github.com/IamTian-Zi).

[Project home](https://iamtian-zi.github.io/MushroomNet/) · [Source](https://github.com/IamTian-Zi/MushroomNet) · [API guide](https://github.com/IamTian-Zi/MushroomNet/blob/main/docs/API.en.md) · [Report an issue](https://github.com/IamTian-Zi/MushroomNet/issues)

Licensed under the [Apache License, Version 2.0](https://www.apache.org/licenses/LICENSE-2.0). A copy is included in the source archive and each wheel.

MushroomNet is a sparse associative memory for online classification. A fixed projection selects a small set of active Kenyon cells for each input. Learning updates their associations in input order. Choose binary familiarity, counts or exponentially decaying counts.

This is the 1.0 release candidate. Use standard CPython 3.10 or later and NumPy 1.23 or later. A matching wheel needs no compiler. Building the source distribution requires a C++17 compiler and CMake 3.18 or later. PyTorch is optional.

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
