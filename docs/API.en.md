# MushroomNet API guide

[中文](API.md) · [Package description](PYPI.md)

## General classification and rejection calibration in 1.4

Run `python examples/classification.py` with just NumPy and MushroomNet. The example draws separate training, calibration and test samples. Classes 0–2 are familiar, 3–4 provide unknown calibration examples and class 5 only appears in the final batch.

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

- `partial_fit` appends labeled rows in order, like the existing `fit`. Both return the model. Use `clear_memory()` for a fresh start. Set the number of classes at construction and use zero-based integer labels.
- `predict_labels(x)` returns a 1-D object array of integers or `None` for abstentions. `score(x,y)` divides correct accepted predictions by all known samples. Pass `reject=False` to either method for plain argmax with integer labels, including the lowest index on ties and empty evidence. Existing score arrays from `predict` and `predict_batch` are unchanged.
- `decide_batch(x, policy=None)` returns a list of ordered decisions. An override leaves the stored policy unchanged. Batch reads support `threads` and `simd`. New methods accept uint8, float32 and float64 feature matrices or 3-D and 4-D image batches flattened in C order without scaling.
- `calibrate(x, y, unknown_data=..., target_fpr=.01, apply=True)` requires nonempty, separately held-out known and unknown samples using the training preprocessing. It only updates the stored policy, which is saved with the model. Earlier forward states retain their original policy. Preview with `apply=False` and test with `decide_batch(x, policy=report.policy)`. Recheck calibration after continued learning or distribution changes.
- The search maximizes correct known accepts under the empirical unknown acceptance cap, then minimizes incorrect known accepts and false accepts in that order. Ties and missing evidence always abstain. Infeasible caps raise `ValueError` without changing the policy. Rejecting everything can be optimal. Inspect `report.accuracy`, `report.rejection_rate`, `report.fpr` and sample counts. The cap applies only to calibration data.

## Dual memory and temporal confirmation in 1.3.2

Both features are opt-in and work independently with FrameProcessor and VideoStream. This example uses features directly. Omit the identity transform for BGR images.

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

- The short layer must use time decay. The long layer reuses its selected cells and stores sparse KC patterns. Two successful writes with matching group and label, 1 to 60 seconds apart and at least 0.7 cosine overlap, promote a pattern. Subsequent confirmations refresh it. Pending and confirmed stores each hold up to 256 entries by default, evicting the oldest first. Long-term half-life must exceed short-term half-life.
- Only labels supplied to the processor that produce a successful write participate. When using keyframes, allow later confirmation with `refresh_after_s`. The pre-write short snapshot is `r.state`. Calling its learn method directly updates only the short layer. Inspect `r.memory_event` and `r.long_scores` for promotions and maximum per-label decayed similarity.
- The long policy defaults to a 0.42 match and a 0.25 margin. Either layer may accept. Disagreement between accepted labels yields `layer_conflict`. Inspect `r.instant` for the fused single-frame result and `r.decision` for the final result. An explicit `TemporalPolicy()` requires three consecutive accepted observations at distinct timestamps. Abstention, a label change or gaps longer than 0.2 seconds restart confirmation. The interim reason is `pending`.
- Use the wrapper's `forget`, `clear_memory` and `advance_decay(seconds=...)` methods. Reset processor history after external edits. Use `memory.save("route.mnd")` and `DualMemory.load("route.mnd")` for the MND1 checkpoint, including pending patterns and clock. A fresh processor starts with empty temporal and keyframe history. Single-layer checkpoints are unchanged.

### Optional multi-sample verification and dropout recovery

This simulation configuration accepts BGR frames. Teach labeled visits before using unlabeled frames for inference. Calibrate on independent routes for your camera.

```python
from mushroomnet import MushroomBody, RejectionPolicy
from mushroomnet.stream import DualMemory, FrameProcessor, KeyframePolicy, TemporalPolicy

short = MushroomBody(learning_rule="decay", decay_mode="time",
                     decay=0.5 ** .25, policy=RejectionPolicy(.78, .58))
memory = DualMemory(short, policy=RejectionPolicy(.20, .08), min_projection=.975)
processor = FrameProcessor(memory, keyframes=KeyframePolicy(),
                           temporal=TemporalPolicy(confirmations=2, max_misses=2))
```

- With `min_projection` enabled, even an accepted short-term prediction must pass verification. The score is the norm of the input projected onto the span of the proposed label's confirmed feature vectors divided by the input norm. Zero input, missing exemplars and low scores yield `unverified` for a proposed label. Read `r.projection` for the score or `None` when verification did not run. A full-rank span cannot distinguish unrelated inputs.
- `max_misses=2` allows two abstentions after confirmation. No label is emitted during the gap. A verified match can resume immediately. An opposite accepted label needs fresh confirmation. Layer conflicts reset history immediately. The time limit runs from the last accepted frame. Reset history between routes.
- The defaults are `min_projection=None` and `max_misses=0`. Verification uses MND2 to store a signed 8-bit feature vector for each confirmed pattern. Treat those features as potentially sensitive. Loading rebuilds orthonormal bases. Refresh, eviction and forgetting can add work to the next verification. Original MND1 files remain supported with verification disabled. Enabling verification requires new labeled visits because MND1 lacks these features.

### Optional local visual memory

Install `mushroomnet[video]`. Use grayscale or HWC BGR frames, either uint8 or float32 / float64 in [0, 1]. The processor teaches after predicting. With deduplication enabled, use `refresh_after_s` to allow another labeled visit to a static view. The video benchmark resets deduplication history at each teaching clip boundary.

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

Teach with `processor.process(frame, timestamp_ns=t, label=place_id)` and omit the label for inference. The same memory works with `VideoStream`. Only successful promotion and refresh store landmarks. An optional custom transform affects the global branch. Local encoding always needs the original image before transformation.

- The default `local=None` skips extraction. The encoder computes ORB keypoints and descriptors at 384×216. Each confirmed pattern must independently support a similarity transform across at least two grid cells.
- `r.local_scores` reports the best decayed inlier count for each label. A match meeting both the minimum support and margin can recover a global abstention as `local_match`. Contradictory accepted labels yield `local_conflict`. A short/long layer conflict always blocks recovery. Read `r.decision` for the final temporal result.
- Save via `memory.save(path)` and reload with `DualMemory.load(path)`. MND3 contains potentially sensitive derived visual features. Refresh, eviction and forgetting update the corresponding landmarks. MND1 and MND2 remain readable but do not contain local landmarks. Cost scales with the number of confirmed patterns and points.

### On-demand local matching and multi-view teaching

Reuse the imports and short-term model above. Both options are independent. The original `LocalPolicy()` still matches every frame.

```python
policy = LocalPolicy(on_demand=True, multiview=True, retry_frames=0)
memory = DualMemory(short, local=policy, min_projection=.975,
                    policy=RejectionPolicy(.20, .08))
processor = FrameProcessor(memory, keyframes=KeyframePolicy(refresh_after_s=4),
                           temporal=TemporalPolicy(2, max_misses=2))
```

- With `on_demand=True`, a global acceptance passing any enabled projection check and reaching `min_global_confidence` (0.25 by default) bypasses local matching. Conflicting layers abstain. Low-confidence candidates and unfamiliar frames still trigger a local check. Skipping a local check can hide a possible disagreement. Labeled frames still extract points for learning.
- `retry_frames=0` checks every uncertain frame. In on-demand mode, setting it to 3 skips up to three retries after abstention with zero local scores. The feature difference must stay within 8% of the anchor norm and 150 ms of its timestamp. These frames abstain. Short-lived places may be missed. Reset history after switching recordings or editing memory externally.
- `r.local_reason` is `matched` when a check ran, even if it failed. Other values are `global`, `conflict`, `stable_miss` and `None` when disabled. Skips have no local scores. Use `r.decision` for the final output.
- With `multiview=True`, promotion or refresh adds up to `max_points` descriptors from four rotated and foreshortened views. Coordinates are mapped back to the original frame. A global abstention plus weak but nonzero geometric support can trigger a second pass with the augmented pool. Strong original matches are retained. Zero initial support cannot be recovered.
- Supervised augmentation does not add KC writes, advance the clock or learn from action rewards. Supply genuine labeled revisits when possible. Old MND3 files still load. Checkpoints using new options require the updated implementation.

### Real camera views, shared fields of view and asynchronous decoding

Pass two verified BGR images of place 0 and a sequence of JPEG byte strings. The example uses local references alone. You can also teach views on an existing trained dual memory.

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

- Set `views_per_label` to 1–64 to store real camera views. The default is 0. A repeated label, group and nonempty view ID refresh the same slot. New references evict the oldest view of that label at capacity. Only supply trusted labels. Insufficient texture returns `False` without eviction. Check `memory.view_count`. Group forgetting removes these references and returns the short-term write count. References use long-term decay and persist across save/load. Teaching does not advance the clock or write KCs. Reset existing processor history after external teaching.
- Enable `match_overlap` to estimate the common image footprint with an affine transform. Real references and supplemental scores are consulted on global abstention with insufficient original local evidence. Layer conflicts still abstain. The estimate provides no calibrated camera pose. Both options are independent of synthetic `multiview` augmentation and disabled by default.
- Default `latest=True` keeps one pending frame and replaces stale frames. With `latest=False`, use synchronous reads by default or set `prefetch` to 1–256 for a bounded FIFO with backpressure. A camera upstream may still drop frames. Video paths use sequential OpenCV reads concurrent with inference.
- The optional `decoder` maps each iterable item or captured image to an independent NumPy image. Parallel workers need bytes or arrays and a thread-safe callback. The worker count may not exceed 32 or the FIFO capacity. Inference and learning run on the consumer in index order. With a fixed rate the decay clock uses source time. The inference cap uses consumption time. Check `latency_ms` for scheduled delivery through decision, `stream.dropped` for overwrites and `stream.rate_limited` for throttling. Use a context manager for early exit.

## Decay clocks in 1.3.1

For `learning_rule="decay"`, choose `decay_mode="writes"` (default), `"frames"` or `"time"`. Retention applies per successful write, source frame or second respectively. Use `decay=0.5 ** (1 / H)` for a half-life of H units.

```python
import numpy as np
from mushroomnet import MushroomBody
from mushroomnet.stream import FrameProcessor, KeyframePolicy

model = MushroomBody(learning_rule="decay", decay_mode="time", decay=0.5 ** 0.25)
p = FrameProcessor(model, transform=lambda x: x,
                   keyframes=KeyframePolicy(refresh_after_s=4))
x = np.ones(750, dtype=np.float32)
p.process(x, label=0, timestamp_ns=0)
result = p.process(x, timestamp_ns=4_000_000_000)
np.testing.assert_allclose(result.state.evidence[0], 0.5, rtol=1e-14)
```

The processor advances external clocks before inference, including rate-limited, unlabeled and duplicate inputs. Source index gaps include overwritten frames. Push calls use a monotonic clock or caller timestamps starting at the first frame. Cameras use read completion times. Paced files use playback FPS and unpaced files use nominal FPS. Supply timestamps for variable-rate recordings.

Direct model calls operate at the current external clock. Without a stream, call `model.advance_decay(frames=1)` or `model.advance_decay(seconds=0.25)` before the next observation. Avoid double counting. Consolidated traces stay protected. `stats()["decay_ticks"]` counts writes, frames or nanoseconds. The new modes use MNET 2 checkpoints storing elapsed ticks. A fresh processor does not count time spent offline. Advance manually for gaps if desired. The default format remains byte-compatible.

Optional `refresh_after_s` expires deduplication history. A fresh labeled observation is still required to write, subject to the write cap. Validate the half-life and rejection thresholds together on independent scenes.

## Individual images and selective learning in 1.3

Reuse a single processor for a stream of images. Pass an optional integer teaching label with each observation. An unlabeled image only queries memory.

```python
import numpy as np
from mushroomnet import MushroomBody
from mushroomnet.stream import FrameProcessor, KeyframePolicy, VideoStream

# For BGR images omit transform. Here the input features are ready.
processor = FrameProcessor(MushroomBody(), transform=lambda x: x, max_fps=30,
                           max_write_fps=10, keyframes=KeyframePolicy())
for i in range(120):
    result = processor.process(np.ones(750), label=0, timestamp_ns=round(i*1e9/120))
    if result is not None:
        assert result.total_ms >= result.processing_ms
assert processor.processed == 30 and processor.write_counts["written"] == 1

def teach_video(model, path, labels):
    with VideoStream(model, path, latest=False, fps=0, labels=labels,
                     group="route-1", keyframes=KeyframePolicy()) as stream:
        for frame in stream:
            pass
    return stream.processor.write_counts
```

- The optional positive `max_fps` caps processing starts before preprocessing and inference. A skipped call returns `None`. The independent `max_write_fps` caps labeled write opportunities. Both default to unlimited. Rates may be lower under jitter. Push calls use monotonic time at entry unless supplied nondecreasing source timestamps in nanoseconds. Stick to a single clock and a single consumer thread.
- `VideoStream` accepts the same caps using wall-clock consumption time after reading and decoding. Its existing `fps` controls playback pacing. At normal completion, `received == processed + dropped + rate_limited`. Silent video works with labels indexed by original frame number. Use `None` for missing labels. Supplying a label handles the write automatically, so do not call `state.learn` again.
- Selection is opt-in. With `KeyframePolicy(min_change=.12, history=32, overlap=.8)`, compare a labeled feature vector with the last committed vector if label and group match. Skip a relative L2 change below .12, dividing by the larger norm and treating two zero vectors as identical. Then compare active cells with matching labels and groups among the last 32 writes. Skip if the intersection covers at least 80% of the smaller set. Set `min_change=0` or `history=0` to disable either stage.
- `write_reason` is `unlabeled`, `write_limit`, `similar`, `duplicate` or `written`. The forward state and decision precede the write. `total_ms` includes selection and writing. History is local to the processor and excluded from checkpoints. Call `reset_history()` after clearing or editing memory externally. It retains counters and rate limits. In writes mode, fewer writes advance the decay clock more slowly, so validate rejection thresholds on independent scenes.

## Live video in 1.2

Install the optional `mushroomnet[video]` extra for capture and Sobel preprocessing, or reuse an existing OpenCV installation. Importing the stream module loads neither OpenCV nor PyTorch.

```python
from mushroomnet import MushroomBody
from mushroomnet.stream import VideoStream, sobel_features

def monitor(model, source, **options):
    with VideoStream(model, source, **options) as stream:
        for frame in stream:
            if frame.index % 30 == 0:
                print(frame.index, frame.decision.label, frame.decision.reason,
                      frame.state.output, frame.latency_ms)
    print(stream.processed, stream.dropped, stream.drop_rate)

import numpy as np
model = MushroomBody()
monitor(model, np.zeros((3, 750)), latest=False, transform=lambda x: x)
# For video, use monitor(model, "flight.avi") or monitor(model, 0) for a camera.
```

An empty model abstains. Load a model trained with matching preprocessing or call `frame.state.learn(labels[frame.index])` with a known teaching signal inside the loop. This reuses the selected cells. Indices start at zero and can skip frames. Only the consumer accesses the model. Avoid concurrent writes.

- `VideoStream(model, source, *, fps=None, latest=True, transform=sobel_features)` accepts camera indices, paths and iterables of NumPy arrays or PyTorch tensors. By default, files follow their nominal FPS and live sources or iterables supply their own pacing. A positive FPS sets the playback clock. Use 0 for no added delay. Use `latest=False, fps=0` for complete, ordered training or offline evaluation.
- Live mode overwrites one pending frame. The drop fraction counts replacements among successful reads. Device losses are invisible. Camera read failures raise an exception. After the first successful file read, OpenCV read failure ends playback, including possible truncation. Use a context manager for early exit. A blocked backend must return before capture can be released.
- The default transform downsamples grayscale or BGR/HWC images to 32 × 27, converts to grayscale, smooths and crops Sobel magnitudes to 25 × 30. It scales uint8 by 1/255 and preserves floating-point scale. For RGB/CHW, pass `transform=lambda x: sobel_features(x, color="rgb", layout="chw")`. Tensors are detached and copied to CPU when needed. A custom transform receives a NumPy array and returns one floating-point feature vector. Precomputed vectors can use `transform=lambda x: x` without OpenCV.
- Monotonic timestamps in nanoseconds mark scheduled delivery, read start, availability, processing start, features ready, forward complete and decision complete. `model_ms` covers forward only. `processing_ms` includes preprocessing and rejection. `latency_ms` starts at scheduled delivery or the start of an unpaced read, ending at the decision. It excludes sensor exposure, upstream buffering and subsequent user actions.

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

In the 1.1.1 batch experiment, eligible integer inputs with at most 8,192 KCs and K up to 64 can share connection loads across two rows. Each row selects its own winners, with lower IDs first on ties. The paired kernel uses a 32 KiB score buffer per worker. Automatic scheduling may launch fewer workers based on the first group. Explicit thread counts still take precedence. Single predictions and online writes retain their original order. Use `predict_batch(X, threads=1, simd=False)` as the serial reference.

Version 1.1.2 also accelerates ordinary floating-point features. Each KC sums its inputs in the original order in double precision. A conservative bound from 128 disjoint groups excludes only cells that cannot win. Equal scores still favor smaller IDs. On the eight-row path, a row with more than 96 candidates switches to the original heap.

The floating-point kernels support up to 1,024 features, ten connections per KC, 1,024–8,192 KCs and K up to 64. Supported GCC/Clang x86 builds use four rows with AVX2 or eight on eligible x86-64 systems with AVX-512F and POPCNT. Eligible integer groups keep their fast path. With 5,000 KCs, the temporary score buffer is about 156 KiB per worker for four rows or 313 KiB for eight, plus packing and selection buffers. Use `threads=1` to limit the number of buffers or `simd=False` for scalar batch projection. No checkpoint conversion or retraining is needed.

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
