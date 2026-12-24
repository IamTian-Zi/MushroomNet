"""Sparse associative memory with a C++17 implementation."""

from importlib.metadata import version
import math
from numbers import Real
from pathlib import Path
import struct
from tempfile import NamedTemporaryFile
import zlib

import numpy as np

from . import _core
from .decision import Decision, RejectionPolicy
from .calibration import CalibrationResult, _calibrate, _check_options

__all__ = ["MushroomBody", "ForwardState", "Decision", "RejectionPolicy", "load",
           "Trainer", "ReplayInfo", "EpochStats", "CalibrationResult"]
__version__ = version("mushroomnet")

# Frozen validation choices for the visual homing task, with decay=0.95.
_DEFAULT_POLICIES = {
    "binary": RejectionPolicy(),
    "count": RejectionPolicy(.70, .55),
    "decay": RejectionPolicy(.39, .36),
}


def _integer(name, value, minimum=1):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer")
    value = int(value)
    if not minimum <= value <= 0xFFFFFFFF:
        raise ValueError(f"{name} must be in [{minimum}, 4294967295]")
    return value


def _adaptive_flag(value):
    if not isinstance(value, (bool, np.bool_)):
        raise TypeError("adaptive_k must be a boolean")
    return bool(value)


def _group_name(value):
    if not isinstance(value, str):
        raise TypeError("group must be a string")
    if not value.strip():
        raise ValueError("group must be nonempty")
    return value


def load(path):
    """Load a complete MushroomNet model from a local checkpoint."""
    return MushroomBody.from_bytes(Path(path).read_bytes())


class ForwardState:
    """One encoded frame bound to its original model. Created by MushroomBody.forward."""

    __slots__ = ("_state", "_policy", "_decision")

    def __init__(self, state: _core.ForwardState, policy=RejectionPolicy()):
        self._state = state
        self._policy = policy
        self._decision = None

    @property
    def coverage(self):
        """Per-channel mean of capped KC traces at forward time."""
        return self._state.coverage

    def decide(self, policy=None) -> Decision:
        """Apply alternate thresholds without re-encoding or reading live memory."""
        if policy is not None:
            if not isinstance(policy, RejectionPolicy):
                raise TypeError("policy must be a RejectionPolicy")
            return policy._evaluate(self.output, self.coverage)
        if self._decision is None:
            self._decision = self._policy._evaluate(self.output, self.coverage)
        return self._decision

    @property
    def novelty(self):
        return self.decide().novelty

    @property
    def conflict(self):
        return self.decide().conflict

    @property
    def confidence(self):
        return self.decide().confidence

    @property
    def unknown(self):
        return self.decide().unknown

    @property
    def label(self):
        """Winning channel, or None if the policy abstained."""
        return self.decide().label

    @property
    def reason(self):
        return self.decide().reason

    @property
    def k(self):
        """Actual number of KCs captured in this frame."""
        return self._state.k

    @property
    def active(self):
        """Copy of the ordered KC indices selected during forward."""
        return self._state.active

    @property
    def output(self):
        """Copy of the original scores, independent of subsequent memory changes."""
        return self._state.output

    @property
    def evidence(self):
        """Unnormalized evidence at forward time."""
        return self._state.evidence

    def read_evidence(self):
        """Current evidence for this frame, without encoding or advancing the clock."""
        return self._state.read_evidence()

    def learn(self, y, *, group=None):
        """Write this frame to channel y, even if other frames have intervened."""
        self._state.learn(_integer("y", y, 0), "" if group is None else _group_name(group))

    def read(self):
        """Read the current memory for the original active indices without re-encoding."""
        return self._state.read()


class MushroomBody:
    """Online memory with binary, count or exponentially discounted count synapses."""

    _backend = None
    _topk_algorithm = "auto"

    @property
    def topk_algorithm(self):
        """Runtime preference for fused CUDA selection, independent of adaptive_k."""
        return self._topk_algorithm

    @topk_algorithm.setter
    def topk_algorithm(self, value):
        if not isinstance(value, str) or value not in ("auto", "radix", "filter"):
            raise ValueError("topk_algorithm must be auto, radix or filter")
        if value == "filter" and self.top_k > 64:
            raise ValueError("filter requires top_k <= 64")
        self._topk_algorithm = value

    @property
    def last_topk_algorithm(self):
        """Last fused projection's row policy, or None outside fused CUDA."""
        return getattr(self._backend, "last_algorithm", None)

    @property
    def device(self):
        """Canonical device string. Reading it never imports PyTorch."""
        return "cpu" if self._backend is None else str(self._backend.device)

    def cpu(self):
        self._backend = None
        return self

    def cuda(self, device=None):
        if device is None:
            return self.to("cuda")
        if isinstance(device, int) and not isinstance(device, bool):
            device = f"cuda:{device}"
        if not str(device).startswith("cuda"):
            raise ValueError("expected a CUDA device")
        return self.to(device)

    def to(self, device):
        """Move projection and batch inference in place. Ordered writes stay native."""
        name = str(device)
        if name in ("cpu", "cpu:0"):
            return self.cpu()
        if name != "cuda" and not (name.startswith("cuda:") and name[5:].isdecimal()):
            raise ValueError("expected cpu, cuda or cuda:N")
        try:
            import torch
        except ImportError as exc:
            raise ImportError("CUDA requires the optional PyTorch dependency") from exc
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable. Use a CUDA-enabled PyTorch build and GPU runtime.")
        index = torch.cuda.current_device() if name == "cuda" else int(name[5:])
        if index >= torch.cuda.device_count():
            raise ValueError("CUDA device index out of range")
        target = f"cuda:{index}"
        if self.device != target:
            from ._cuda import make_backend
            self._backend = make_backend(self, target)
        return self

    def __init__(self, input_dim=750, kc_dim=5000, fan_in=10, top_k=50,
                 output_dim=2, learning_rule="binary", seed=123, *, wiring=None, decay=None,
                 adaptive_k=True, min_k=None, policy=None, topk_algorithm="auto",
                 decay_mode="writes"):
        if policy is not None and not isinstance(policy, RejectionPolicy):
            raise TypeError("policy must be a RejectionPolicy")
        d = _integer("input_dim", input_dim)
        n = _integer("kc_dim", kc_dim)
        f = _integer("fan_in", fan_in)
        k = _integer("top_k", top_k)
        m = _integer("output_dim", output_dim)
        seed = _integer("seed", seed, 0)
        if k > n:
            raise ValueError("top_k cannot exceed kc_dim")
        adaptive_k = _adaptive_flag(adaptive_k)
        min_k = 0 if min_k is None else _integer("min_k", min_k)
        if min_k > k:
            raise ValueError("min_k cannot exceed top_k")
        if not isinstance(learning_rule, str) or learning_rule not in ("binary", "count", "decay"):
            raise ValueError("learning_rule must be 'binary', 'count' or 'decay'")
        self._policy = _DEFAULT_POLICIES[learning_rule] if policy is None else policy
        if decay is not None and learning_rule != "decay":
            raise ValueError("decay is only applicable to learning_rule='decay'")
        if not isinstance(decay_mode, str) or decay_mode not in ("writes", "frames", "time"):
            raise ValueError("decay_mode must be writes, frames or time")
        if decay_mode != "writes" and learning_rule != "decay":
            raise ValueError("external decay clocks require learning_rule='decay'")
        if decay is None:
            decay = 0.95
        if isinstance(decay, bool) or not isinstance(decay, Real):
            raise TypeError("decay must be a real number")
        if not 0 <= decay <= 1:
            raise ValueError("decay must be in [0, 1]")
        if wiring is not None:
            if not isinstance(wiring, np.ndarray) or wiring.dtype.kind not in "iu":
                raise TypeError("wiring must be an integer NumPy array")
            if wiring.shape != (n, f):
                raise ValueError(f"expected wiring shape ({n}, {f})")
            if int(wiring.min()) < 0 or int(wiring.max()) >= d:
                raise ValueError("wiring index outside input range")
            wiring = np.ascontiguousarray(wiring, dtype=np.uint32)
        self._input_dim = d
        self._output_dim = m
        self._learning_rule = learning_rule
        self._decay = float(decay) if learning_rule == "decay" else None
        self._model = _core.MushroomBody(d, n, f, k, m, seed, wiring, learning_rule, float(decay),
                                         adaptive_k, min_k, decay_mode)
        self.topk_algorithm = topk_algorithm

    @property
    def input_dim(self):
        return self._input_dim

    @property
    def output_dim(self):
        return self._output_dim

    def to_bytes(self) -> bytes:
        """Native snapshot followed by the decision policy and a CRC32."""
        body = self._model.serialize() + struct.pack(
            "<dd", self.policy.min_familiarity, self.policy.min_confidence)
        return body + struct.pack("<I", zlib.crc32(body))

    @classmethod
    def from_bytes(cls, data):
        """Restore all mutable state, including hidden synapses and lazy decay."""
        if not isinstance(data, bytes):
            raise TypeError("expected checkpoint bytes")
        if len(data) < 28 or zlib.crc32(memoryview(data)[:-4]) != struct.unpack_from("<I", data, -4)[0]:
            raise ValueError("truncated or corrupt MushroomNet checkpoint")
        obj = cls.__new__(cls)
        obj._policy = RejectionPolicy(*struct.unpack_from("<dd", data, -20))
        (obj._model, obj._input_dim, obj._output_dim, obj._learning_rule,
         decay) = _core.MushroomBody.deserialize(data[:-20])
        obj._decay = decay if obj._learning_rule == "decay" else None
        return obj

    def save(self, path):
        """Replace path only after the complete checkpoint was written and closed."""
        path = Path(path)
        data = self.to_bytes()
        tmp = NamedTemporaryFile(dir=path.parent, delete=False)
        try:
            with tmp:
                tmp.write(data)
            Path(tmp.name).replace(path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)

    @property
    def adaptive_k(self):
        """Select fewer KCs for familiar inputs. Changes apply to future encodings."""
        return self._model.adaptive_k

    @adaptive_k.setter
    def adaptive_k(self, enabled):
        self._model.adaptive_k = _adaptive_flag(enabled)

    @property
    def min_k(self):
        """Lower bound in adaptive mode, defaulting to ceil(top_k / 2)."""
        return self._model.min_k

    @property
    def top_k(self):
        """Upper bound in adaptive mode and exact count in fixed mode."""
        return self._model.top_k

    @property
    def learning_rule(self):
        return self._learning_rule

    @property
    def decay(self):
        """Retention per write, input frame or second, or None for non-decaying rules."""
        return self._decay

    @property
    def decay_mode(self):
        """The decay clock. Stream processors drive frame and time modes."""
        return self._model.decay_mode

    def advance_decay(self, *, frames=None, seconds=None):
        """Advance an external clock without learning. Direct model calls use snapshots."""
        if self.decay_mode == "frames" and seconds is None and frames is not None:
            if isinstance(frames, bool) or not isinstance(frames, (int, np.integer)) or frames < 0:
                raise ValueError("frames must be a nonnegative integer")
            ticks = int(frames)
        elif self.decay_mode == "time" and frames is None and seconds is not None:
            if (isinstance(seconds, bool) or not isinstance(seconds, Real) or
                    not math.isfinite(seconds) or seconds < 0):
                raise ValueError("seconds must be finite and nonnegative")
            ticks = round(float(seconds) * 1e9)
        else:
            raise ValueError("pass frames for frame mode or seconds for time mode")
        if ticks > (1 << 64) - 1:
            raise OverflowError("decay clock exhausted")
        self._model.advance_decay(ticks)

    def _features(self, x):
        if not isinstance(x, np.ndarray) or x.dtype.type not in (np.float32, np.float64):
            raise TypeError("x must be a float32 or float64 NumPy array")
        if x.shape != (self._input_dim,):
            raise ValueError(f"expected x shape ({self._input_dim},)")
        return np.ascontiguousarray(x, dtype=np.float64)

    def encode(self, x):
        """Return the selected KC indices in descending score order, smaller indices first on ties."""
        if self._backend is not None:
            return self.forward(x).active
        return self._model.encode(self._features(x))

    def forward(self, x) -> ForwardState:
        """Encode once and retain the selected indices and the prediction at this instant."""
        if self._backend is not None:
            return self._projected(next(self._candidates(self._features(x)[None])))
        return ForwardState(self._model.forward(self._features(x)), self._policy)

    def _candidates(self, rows):
        if self._backend is None:
            return (None for _ in rows)
        return self._backend.candidates(self, np.ascontiguousarray(rows))

    def _projected(self, ids):
        return ForwardState(self._model.forward_candidates(ids), self._policy)

    @property
    def policy(self):
        """Default rejection policy for new frames."""
        return self._policy

    def predict_label(self, x) -> int | None:
        """Return a channel index or None when evidence is insufficient or ambiguous."""
        return self.forward(x).label

    def predict(self, x):
        """Binary familiarity or normalized count shares. No evidence gives all zeros."""
        if self._backend is not None:
            return self.predict_batch(self._features(x)[None])[0]
        return self._model.predict(self._features(x))

    @staticmethod
    def simd_available() -> bool:
        """Whether this build and CPU can use the four-row AVX2 kernel."""
        return _core.MushroomBody.simd_available()

    def predict_batch(self, x, *, threads=0, simd=True):
        """Predict a (rows, input_dim) matrix without writes, returning float64 scores.

        threads=0 selects workers by batch length. Set threads=1 for serial
        execution or simd=False to force scalar projection. No input mutation
        or concurrent model updates are supported while inference is running.
        """
        matrix, threads, simd = self._inference_inputs(x, threads, simd)
        if self._backend is not None:
            return self._backend.predict(self, matrix).cpu().numpy()
        return self._model.predict_batch(matrix, threads, simd)

    def _inference_inputs(self, x, threads, simd):
        threads = _integer("threads", threads, 0)
        if not isinstance(simd, (bool, np.bool_)):
            raise TypeError("simd must be a boolean")
        if not isinstance(x, np.ndarray) or x.dtype.type not in (np.float32, np.float64):
            raise TypeError("x must be a float32 or float64 NumPy array")
        if x.ndim != 2 or x.shape[1] != self._input_dim:
            raise ValueError(f"expected x shape (rows, {self._input_dim})")
        matrix = np.require(x, dtype=x.dtype.type, requirements=["C", "A"])
        return matrix, threads, bool(simd)

    def _decision_inputs(self, x, threads, simd):
        matrix, threads, simd = self._inference_inputs(self._batch_features(x), threads, simd)
        if self._backend is None:
            return self._model.decision_inputs(matrix, threads, simd)
        # Project the batch on device, keep the same ordered read as forward().
        scores = np.empty((len(matrix), self.output_dim), dtype=np.float64)
        hits = np.empty_like(scores)
        for i, ids in enumerate(self._candidates(matrix)):
            frame = self._projected(ids)
            scores[i], hits[i] = frame.output, frame.coverage
        return scores, hits

    def decide_batch(self, x, *, policy=None, threads=0, simd=True) -> list[Decision]:
        """Read without learning. Each decision matches forward(row).decide(policy)."""
        if policy is None:
            policy = self.policy
        if not isinstance(policy, RejectionPolicy):
            raise TypeError("policy must be a RejectionPolicy")
        scores, hits = self._decision_inputs(x, threads, simd)
        return [policy._evaluate(row, coverage) for row, coverage in zip(scores, hits)]

    def predict_labels(self, x, *, reject=True, threads=0, simd=True):
        """Return labels with None for abstentions. reject=False uses plain argmax."""
        if type(reject) is not bool:
            raise TypeError("reject must be a boolean")
        if not reject:
            return self.predict_batch(self._batch_features(x), threads=threads, simd=simd).argmax(axis=1)
        decisions = self.decide_batch(x, threads=threads, simd=simd)
        return np.asarray([d.label for d in decisions], dtype=object)

    def score(self, x, y, *, reject=True, threads=0, simd=True) -> float:
        """Fraction correct over all labeled inputs. Abstentions count as misses."""
        rows, labels = self._training_inputs(x, y, None)
        if not len(rows):
            raise ValueError("score requires at least one sample")
        predicted = self.predict_labels(rows, reject=reject, threads=threads, simd=simd)
        return float(np.mean(predicted == labels))

    def calibrate(self, x, y, *, unknown_data, target_fpr=.01, apply=True,
                  threads=0, simd=True) -> CalibrationResult:
        """Tune on independent known and unknown validation data, never on test data.

        Maximize correct known accepts subject to the empirical false-positive cap.
        Only the rejection policy can change. Use apply=False to preview.
        """
        _check_options(target_fpr, apply)
        rows, labels = self._training_inputs(x, y, None)
        other = self._batch_features(unknown_data)
        if not len(rows) or not len(other):
            raise ValueError("calibration needs both known and unknown validation samples")
        result = _calibrate(self._decision_inputs(rows, threads, simd), labels,
                            self._decision_inputs(other, threads, simd), float(target_fpr), apply)
        if apply:
            self._policy = result.policy
        return result

    def _batch_features(self, x):
        if not isinstance(x, np.ndarray) or x.dtype.type not in (np.float32, np.float64, np.uint8):
            raise TypeError("expected a float32, float64 or uint8 NumPy array")
        if x.ndim not in (2, 3, 4):
            raise ValueError("expected a batch of feature vectors or images")
        if np.prod(x.shape[1:]) != self._input_dim:
            raise ValueError(f"each sample must contain {self._input_dim} values")
        flat = x.reshape(x.shape[0], self._input_dim)
        return flat.astype(np.float32) if flat.dtype == np.uint8 else flat

    def predict_images(self, images, *, threads=0, simd=True):
        """Flatten grayscale or color images in logical C order, without resizing or scaling."""
        if not isinstance(images, np.ndarray):
            raise TypeError("images must be a NumPy array")
        if images.ndim not in (3, 4):
            raise ValueError("expected (N,H,W), (N,C,H,W) or (N,H,W,C)")
        return self.predict_batch(self._batch_features(images), threads=threads, simd=simd)

    def _training_inputs(self, x, y, group):
        rows = self._batch_features(x)
        labels = np.asarray(y)
        if labels.shape != (len(rows),):
            raise ValueError("expected one label per input row")
        if labels.size and labels.dtype.kind not in "iu":
            raise TypeError("labels must be integers")
        if labels.size and (int(labels.min()) < 0 or int(labels.max()) >= self.output_dim):
            raise ValueError("label outside output range")
        if group is not None:
            _group_name(group)
        if not np.isfinite(rows).all():
            raise ValueError("expected finite features")
        return rows, labels

    def _train_rows(self, x, y, group, record):
        rows, labels = self._training_inputs(x, y, group)
        scores = np.empty((len(rows), self.output_dim)) if record else None
        if hasattr(self._backend, "training_chunks"):
            for start, ids, _, output, _ in self._ordered_chunks(rows, labels, group, record, False):
                if record:
                    scores[start:start+len(ids)] = output
            return scores
        for i, (row, label, ids) in enumerate(zip(rows, labels, self._candidates(rows))):
            if record or ids is not None:
                frame = self.forward(row) if ids is None else self._projected(ids)
                if record:
                    scores[i] = frame.output
                frame.learn(label, group=group)
            else:
                self.learn(row, label, group=group)
        return scores

    def _ordered_chunks(self, rows, labels, group, record, novelty):
        labels = np.ascontiguousarray(labels, dtype=np.uint32)
        start = 0
        for ids in self._backend.training_chunks(self, np.ascontiguousarray(rows)):
            y = labels[start:start+len(ids)]
            out, values = self._model.candidate_batch(ids, y, group or "", True, record, novelty)
            yield start, ids, y, out, values
            start += len(ids)

    def fit(self, x, y, *, group=None):
        """Append a batch in order without resetting or shuffling memory."""
        self._train_rows(x, y, group, False)
        return self

    def partial_fit(self, x, y, *, group=None):
        """Append one labeled batch in order. Like fit(), never clears memory."""
        return self.fit(x, y, group=group)

    def learn_batch(self, x, y, *, group=None):
        """Return each row's scores just before its write. Earlier writes are visible."""
        return self._train_rows(x, y, group, True)

    def evidence(self, x):
        """Return familiarity or mean (discounted) counts over active KCs per channel."""
        if self._backend is not None:
            return self.forward(x).evidence
        return self._model.evidence(self._features(x))

    def learn(self, x, y, *, group=None):
        """Write one observation, optionally tagged for consolidation and removal."""
        if self._backend is not None:
            return self.forward(x).learn(y, group=group)
        self._model.learn(self._features(x), _integer("y", y, 0),
                          "" if group is None else _group_name(group))

    @property
    def groups(self):
        """Metadata snapshot for explicitly named groups, excluding untagged writes."""
        return self._model.groups

    def consolidate(self, group):
        """Prioritize this group's KCs and suspend its decay, including future writes."""
        self._model.consolidate(_group_name(group))

    def release(self, group):
        """Resume normal competition and decay without discarding hidden writes."""
        self._model.release(_group_name(group))

    def forget(self, group) -> int:
        """Remove a group's traces. Return its write count without rewinding time."""
        return self._model.forget(_group_name(group))

    def clear_memory(self):
        """Reset weights and sample count while retaining the projection."""
        self._model.clear_memory()

    @property
    def wiring(self):
        """Return a (kc_dim, fan_in) uint32 copy of the projection."""
        return self._model.wiring

    @property
    def weights(self):
        """Effective synapses as uint8 (binary), uint64 (count) or float64 (decay)."""
        return self._model.weights

    def stats(self):
        """Report writes, activation, occupancy, binary saturation and storage bytes."""
        result = dict(self._model.stats(), learning_rule=self.learning_rule, decay=self.decay)
        if self.learning_rule == "decay":
            result.update(decay_mode=self.decay_mode, decay_ticks=self._model.decay_ticks)
        if self._backend is not None:
            from ._cuda import ParallelBackend
            result.update(device=self.device, device_bytes=self._backend.storage_bytes,
                          cuda_backend="fused" if isinstance(self._backend, ParallelBackend) else "torch",
                          topk_algorithm=self.topk_algorithm,
                          last_topk_algorithm=self.last_topk_algorithm)
        return result


from .trainer import EpochStats, ReplayInfo, Trainer
