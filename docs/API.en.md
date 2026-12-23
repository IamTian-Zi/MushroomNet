# MushroomNet API guide

[中文](API.md) · [Package description](PYPI.md)

## One observation at a time

The example below fixes the wiring so the scores can be checked by hand. Each of eight Kenyon cells reads one input. The three highest activations win. The first observation marks cells 0, 2 and 5 for class 0. The second marks cells 1, 3 and 6 for class 1. A query activating cells 0, 2 and 6 overlaps two cells with class 0 and one with class 1.

```python
import numpy as np
import mushroomnet as mn

memory = mn.MushroomBody(input_dim=8, kc_dim=8, fan_in=1, top_k=3,
                         output_dim=2, wiring=np.arange(8)[:, None],
                         adaptive_k=False)
inputs = np.eye(8, dtype=np.float32)
left = inputs[[0, 2, 5]].sum(axis=0)
right = inputs[[1, 3, 6]].sum(axis=0)
query = inputs[[0, 2, 6]].sum(axis=0)
memory.learn(left, 0)
memory.learn(right, 1)
np.testing.assert_allclose(memory.predict(query), [2/3, 1/3])
```

Subsequent examples reuse these variables. For ordinary training, omit `wiring` to generate a fixed sparse projection using `seed`. Lower cell indices win ties. Call `help(mn.MushroomBody)` for the full constructor.

## Input and output contracts

Let D be `input_dim`, C be `output_dim` and N the batch size. Use finite values and keep feature order, image layout and preprocessing consistent across training and inference.

| Call | Input | Result |
| --- | --- | --- |
| `encode(x)` | Float32 or float64 NumPy vector of length D | Ordered active cell indices |
| `predict(x)` | Same vector | C float64 scores |
| `predict_label(x)` | Same vector | Zero-based label or `None` |
| `predict_batch(X)` | Float32 or float64 NumPy matrix (N, D) | (N, C) float64 scores without writes |
| `predict_images(images)` | (N,H,W), (N,Cin,H,W) or (N,H,W,Cin), including uint8 | Same scores as flattening each image in C order with D values |
| `fit(X, y, group=None)` | Two to four dimensions, including uint8, with N integer labels in [0,C) | Appends observations in order and returns the model |
| `learn_batch(X, y)` | Same batch and labels | Scores for each row **before** its write, including the effect of preceding rows |

No automatic image normalization, channel reordering or resizing occurs. Use `threads=1, simd=False` for a serial CPU reference. Keep inputs and model state unchanged during concurrent read operations.

In v1.1, CPU inference automatically selects a sparse integer projection for eligible small inputs with ten connections per KC. Every feature must scale exactly to a bounded integer using the same power of two. Other inputs retain the original ordered double sums. Keep your original features and checkpoints. Ties still favor lower KC IDs.

On eligible x86-64 GCC/Clang builds with AVX-512F, BW and POPCNT, the implementation can process 32 KCs at once for up to 64 features and at least 512 KCs. Other CPUs can use the portable integer or floating-point kernels. `simd_available()` still reports AVX2 batch support. It does not identify the kernel chosen for an input.

```python
batch = np.stack([left, right, query])
images = batch.astype(np.uint8).reshape(3, 2, 4)
np.testing.assert_array_equal(memory.predict_images(images), memory.predict_batch(batch))
```

## Scores and decisions

Binary scores measure per-label familiarity. Counts and decayed counts yield normalized shares when evidence exists. With no evidence every score is zero. Calling argmax alone would then choose class 0. For a decision that can abstain, use `predict_label` or inspect a captured frame.

```python
frame = memory.forward(query)
decision = frame.decide(mn.RejectionPolicy(min_familiarity=0.8, min_confidence=0.4))
print(decision.label, decision.reason, frame.k, frame.active)
before = frame.output.copy()
frame.learn(0, group="review")
np.testing.assert_array_equal(frame.output, before)
np.testing.assert_allclose(frame.read(), [1.0, 1/3])
assert memory.forget("review") == 1
np.testing.assert_allclose(frame.read(), before)
```

The `ForwardState` belongs to the model that produced it. It retains the original selected cells, scores, coverage and evidence. Use `read()` and `read_evidence()` for current values on those cells. No second projection is needed. The decision exposes `label`, `reason`, `unknown`, `novelty`, `conflict` and `confidence`. Rejection defaults come from a visual homing task. Calibrate on a separate validation set with familiar and unfamiliar inputs before deploying on a new task.

## Memory and persistence

`learning_rule` accepts `binary`, `count` and `decay`. With decay, retention defaults to 0.95 per successful write. Predictions do not advance that clock. A group name allows later consolidation or removal. Consolidation prioritizes the group's cells and suspends decay for its evidence. Releasing the group lifts that protection. Only tagged writes can be selectively removed. Use `clear_memory()` to reset all associations while keeping the projection.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

memory.fit(batch[:2], np.array([0, 1]), group="route")
memory.consolidate("route")
with TemporaryDirectory() as directory:
    path = Path(directory) / "route.mnet"
    memory.save(path)
    restored = mn.load(path)

np.testing.assert_array_equal(restored.predict_batch(batch), memory.predict_batch(batch))
restored.release("route")
assert restored.forget("route") == 2
```

`to_bytes()` and `MushroomBody.from_bytes(data)` provide the in-memory equivalent. Checkpoints preserve projection, associations, group information and rejection thresholds. Trainer replay buffers, external data and caller-owned random generators are outside the model snapshot. Load only trusted files. An invalid checkpoint raises ValueError. Missing files raise FileNotFoundError.

## Training and PyTorch

`Trainer.fit` consumes an iterable of (features, labels) batches, a PyTorch Dataset, or a DataLoader. Use a reusable source for multiple epochs. `standard` performs one ordered pass per epoch. The other built-in strategies are `replay`, `balanced`, `hard`, `novelty` and `adaptive`. A custom strategy receives a `ReplayInfo` and returns a finite priority. Read the sequence of `EpochStats` in `trainer.history`.

```python
trainer = mn.Trainer(restored, strategy="balanced", replay_ratio=0.5, seed=123)
trainer.fit([(batch, np.array([0, 1, 0]))])
print(trainer.history[-1])
```

Install a compatible PyTorch 2 or newer build before importing the optional adapter. The layer shares the supplied memory. It performs explicit updates and has no gradient path through the memory. Tensor scores are float64 on the input device.

```python
import torch
from mushroomnet.torch import MushroomLayer

head = MushroomLayer(restored)
scores = head(torch.from_numpy(batch))
np.testing.assert_array_equal(scores.numpy(), restored.predict_batch(batch))
```

Models, layers and trainers support `.cpu()`, `.cuda()` and `.to(device)`. Projection and batch inference can run on CUDA. Ordered memory writes remain on the CPU. A compatible Linux GPU toolchain is required for fused kernels. Check `memory.stats()` to see which backend is active.

## Selection and upgrades

- `adaptive_k=True` allows the active count to range from `min_k` (by default half of `top_k`, rounded up) to `top_k`. Set it to False for exactly `top_k` cells.
- Fused CUDA accepts `topk_algorithm="auto"`, `"radix"` or `"filter"`. The filter path requires `top_k <= 64`. `last_topk_algorithm` may be `mixed` for a heterogeneous batch, or `None` before projection or outside the fused backend.
- Keep a backup when upgrading. Version 0.9.5 checkpoints load directly into the 1.0 release on the CPU with the runtime preference reset to `auto`. Reapply device and algorithm preferences after loading.
- The public Python contract covers the eight names in `mn.__all__` and the optional `MushroomLayer`. The compatibility suite checks the 0.9.5 signatures, defaults and real checkpoint fixtures. Private modules, C++ binary compatibility, benchmark scripts and scheduling thresholds may change.
