"""Ordered online learning with optional bounded, end-of-epoch replay."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import islice
from numbers import Real
import sys

import numpy as np

from . import MushroomBody, _group_name, _integer
from .decision import RejectionPolicy


@dataclass(frozen=True, slots=True)
class ReplayInfo:
    """Read-only inputs to a custom priority function. Larger priorities go first."""
    index: int
    label: int
    error: float
    novelty: float
    conflict: float
    rarity: float


@dataclass(frozen=True, slots=True)
class EpochStats:
    observed: int
    replayed: int
    buffer_size: int
    buffer_bytes: int
    replay_counts: dict


@dataclass(slots=True)
class _Sample:
    index: int
    x: np.ndarray
    label: int
    novelty: float
    candidates: np.ndarray | None = None


def _array(x):
    if "torch" in sys.modules and isinstance(x, sys.modules["torch"].Tensor):
        return x.detach().cpu().resolve_conj().resolve_neg().numpy()
    return np.asarray(x)


def _unit(name, value):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number")
    if not 0 <= value <= 1:
        raise ValueError(f"{name} must be in [0, 1]")
    return float(value)


def _balanced(samples, count, rng):
    """Round robin over classes. Refill a class only after exhausting its pool."""
    pools = defaultdict(list)
    for i, sample in enumerate(samples):
        pools[sample.label].append(i)
    queues = defaultdict(list)
    classes = list(pools)
    while count:
        rng.shuffle(classes)
        for label in classes:
            if not queues[label]:
                queues[label] = rng.permutation(pools[label]).tolist()
            yield queues[label].pop()
            count -= 1
            if not count:
                return


class Trainer:
    """Train a MushroomBody or MushroomLayer from labeled samples or batches.

    Each epoch appends inputs in source order. Optional replay draws from a
    fresh uniform reservoir of that epoch only. No test data is needed.
    A callable strategy takes ReplayInfo and returns a finite priority.
    augment(image, label, rng) returns a transformed (image, label) for replay.
    """

    STRATEGIES = ("standard", "replay", "balanced", "hard", "novelty", "adaptive")

    def __init__(self, model, strategy="standard", *, replay_size=1000, replay_ratio=.25,
                 seed=123, exploration=.1, weights=(.5, .2, .2, .1), augment=None):
        if not isinstance(model, MushroomBody):
            if "torch" not in sys.modules:
                raise TypeError("expected a MushroomBody or MushroomLayer")
            from .torch import MushroomLayer
            if not isinstance(model, MushroomLayer):
                raise TypeError("expected a MushroomBody or MushroomLayer")
        if not callable(strategy) and (not isinstance(strategy, str) or strategy not in self.STRATEGIES):
            raise ValueError(f"strategy must be one of {self.STRATEGIES} or a callable")
        if augment is not None and not callable(augment):
            raise TypeError("augment must be callable")
        self.model = model
        self.strategy = strategy
        self.replay_size = _integer("replay_size", replay_size)
        self.replay_ratio = _unit("replay_ratio", replay_ratio)
        self.exploration = _unit("exploration", exploration)
        w = np.asarray(weights, dtype=np.float64)
        if (w.shape != (4,) or not np.isfinite(w).all() or (w < 0).any()
                or not np.isfinite(w.sum()) or w.sum() <= 0):
            raise ValueError("weights must be four finite nonnegative numbers with a positive sum")
        self.weights = tuple(map(float, w / w.sum()))
        self.augment = augment
        self.history = []
        self._rng = np.random.default_rng(_integer("seed", seed, 0))

    @property
    def memory(self):
        return self.model if isinstance(self.model, MushroomBody) else self.model.memory

    @property
    def device(self):
        return self.memory.device

    def to(self, device):
        self.memory.to(device)
        return self

    def cpu(self):
        return self.to("cpu")

    def cuda(self, device=None):
        self.memory.cuda(device)
        return self

    def _priority(self, sample, freq, largest):
        if self.strategy == "novelty":
            return sample.novelty
        state = (self.memory.forward(sample.x.reshape(-1)) if sample.candidates is None
                 else self.memory._projected(sample.candidates))
        scores = state.output
        y = sample.label
        target = float(scores[y])
        scores[y] = 0
        error = (1 + float(scores.max()) - target) / 2
        if self.strategy == "hard":
            return error
        rarity = 1 - freq[y]/largest
        if callable(self.strategy):
            score = self.strategy(ReplayInfo(sample.index, y, error, sample.novelty,
                                             state.conflict, rarity))
            if not isinstance(score, Real) or not np.isfinite(score):
                raise ValueError("a custom priority must be a finite number")
            return float(score)
        return sum(w*v for w, v in zip(self.weights, (error, sample.novelty, state.conflict, rarity)))

    def _batch_priorities(self, samples, freq, largest):
        # No writes during scoring. Keep the same arithmetic and stable
        # Python ranking as _priority, including ties and single-class models.
        result = []
        for start in range(0, len(samples), 1024):
            part = samples[start:start+1024]
            ids = np.stack([s.candidates for s in part])
            y = np.array([s.label for s in part], dtype=np.uint32)
            out, _ = self.memory._model.candidate_batch(ids, y, "", False, True, False)
            best = out.max(axis=1)
            second = (np.partition(out, -2, axis=1)[:, -2] if out.shape[1] > 1
                      else np.zeros(len(part)))
            conflict = np.divide(second, best, out=np.zeros_like(best), where=best != 0)
            rows = np.arange(len(part))
            target = out[rows, y]
            out[rows, y] = 0.
            errors = (1 + out.max(axis=1) - target) / 2
            if self.strategy == "hard":
                result.extend(errors.tolist())
            else:
                for sample, error, clash in zip(part, errors, conflict):
                    terms = (float(error), sample.novelty, float(clash), 1 - freq[sample.label]/largest)
                    result.append(sum(w*v for w, v in zip(self.weights, terms)))
        return result

    def _select(self, samples, count, freq):
        rng = self._rng
        if self.strategy == "balanced":
            yield from _balanced(samples, count, rng)
            return
        if self.strategy != "replay":
            # Freeze priorities before the first replay. Random tie breaking
            # prevents identical scores from always selecting the first rows.
            largest = max(freq.values())
            if (not callable(self.strategy) and self.strategy in ("hard", "adaptive") and
                    all(s.candidates is not None for s in samples) and
                    type(self.memory.policy) is RejectionPolicy):
                scores = self._batch_priorities(samples, freq, largest)
            else:
                scores = [self._priority(s, freq, largest) for s in samples]
        while count:
            n = min(count, len(samples))
            order = rng.permutation(len(samples)).tolist()
            if self.strategy == "replay":
                yield from order[:n]
            else:
                random_n = int(n*self.exploration + .5) if self.strategy == "adaptive" else 0
                ranked = sorted(order[random_n:], key=scores.__getitem__, reverse=True)
                selected = order[:random_n] + ranked[:n-random_n]
                # Ranking determines membership, not which class gets the last writes.
                yield from sorted(selected, key=lambda i: samples[i].index)
            count -= n

    def _epoch(self, batches, group, on_step):
        memory = self.memory
        replay = self.strategy != "standard" and self.replay_ratio > 0
        pool, freq, replayed = [], Counter(), Counter()
        seen = 0
        for x, y in batches:
            x, y = _array(x), _array(y)
            if y.ndim == 0:
                x, y = x[None], y[None]
            rows, labels = memory._training_inputs(x, y, group)
            if (on_step is None and hasattr(memory._backend, "training_chunks")
                    and type(memory.policy) is RejectionPolicy):
                for start, ids, targets, _, novelty in memory._ordered_chunks(
                        rows, labels, group, False, replay):
                    if replay:
                        for i, label in enumerate(targets.tolist()):
                            freq[label] += 1
                            index = seen+i
                            slot = index if index < self.replay_size else int(self._rng.integers(index+1))
                            if slot < self.replay_size:
                                image = rows[start+i].copy().reshape(x.shape[1:])
                                sample = _Sample(index, image, label, float(novelty[i]), ids[i].copy())
                                if slot == len(pool):
                                    pool.append(sample)
                                else:
                                    pool[slot] = sample
                    seen += len(ids)
                continue
            for row, label, ids in zip(rows, labels, memory._candidates(rows)):
                label = int(label)
                frame = memory._projected(ids) if ids is not None else None
                if replay:
                    freq[label] += 1
                    slot = seen if seen < self.replay_size else int(self._rng.integers(seen+1))
                    if slot < self.replay_size:
                        if frame is None:
                            frame = memory.forward(row)
                        sample = _Sample(seen, row.copy().reshape(x.shape[1:]), label, frame.novelty,
                                         None if ids is None else ids.copy())
                        if slot == len(pool):
                            pool.append(sample)
                        else:
                            pool[slot] = sample
                if frame is not None:
                    frame.learn(label, group=group)
                else:
                    memory.learn(row, label, group=group)
                seen += 1
                if on_step is not None:
                    on_step(seen)

        budget = int(seen*self.replay_ratio + .5) if replay else 0
        if budget:
            order = self._select(pool, budget, freq)
            if (on_step is None and self.augment is None and not callable(self.strategy)
                    and hasattr(memory._backend, "training_chunks")
                    and all(s.candidates is not None for s in pool)):
                while part := [pool[i] for i in islice(order, 1024)]:
                    ids = np.stack([s.candidates for s in part])
                    y = np.array([s.label for s in part], dtype=np.uint32)
                    memory._model.candidate_batch(ids, y, group or "", True, False, False)
                    replayed.update(y.tolist())
            for step, idx in enumerate(order, 1):
                s = pool[idx]
                x, y = s.x, s.label
                if self.augment is not None:
                    x, y = self.augment(x.copy(), y, self._rng)
                    x = _array(x)
                    if x.shape != s.x.shape:
                        raise ValueError("augmentation must preserve the sample shape")
                    x = memory._batch_features(x[None])[0]
                    y = _integer("augmented label", _array(y).item(), 0)
                if self.augment is None and s.candidates is not None:
                    memory._projected(s.candidates).learn(y, group=group)
                else:
                    memory.learn(x.reshape(-1), y, group=group)
                replayed[y] += 1
                if on_step is not None:
                    on_step(seen+step)
        return EpochStats(seen, budget, len(pool), sum(s.x.nbytes for s in pool), dict(replayed))

    def fit(self, data, *, epochs=1, batch_size=64, group=None, max_batches=None, on_step=None):
        """Consume a Dataset, DataLoader or iterable of (inputs, labels) pairs.

        batch_size applies to bare PyTorch datasets only. on_step receives the
        one-based write number within each epoch, including replay writes.
        """
        epochs = _integer("epochs", epochs)
        batch_size = _integer("batch_size", batch_size)
        if group is not None:
            _group_name(group)
        if max_batches is not None:
            max_batches = _integer("max_batches", max_batches)
        if on_step is not None and not callable(on_step):
            raise TypeError("on_step must be callable")
        if "torch" in sys.modules:
            from torch.utils.data import Dataset, DataLoader
            if isinstance(data, Dataset):
                data = DataLoader(data, batch_size=batch_size, shuffle=False)
        if epochs > 1 and hasattr(data, "__next__"):
            raise ValueError("multiple epochs require a reusable dataset or loader")
        for _ in range(epochs):
            batches = data if max_batches is None else islice(data, max_batches)
            self.history.append(self._epoch(batches, group, on_step))
        return self
