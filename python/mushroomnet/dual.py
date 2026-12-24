"""Bounded long-term KC patterns and causal confirmation for streaming models."""
from base64 import b64decode, b64encode
from dataclasses import asdict, dataclass, replace
import json
import math
from numbers import Real
from pathlib import Path
import struct
from tempfile import NamedTemporaryFile
import zlib

import numpy as np

from . import MushroomBody, RejectionPolicy, _integer, _group_name
from .decision import Decision
from .local import LocalPolicy, _Encoder, _Landmarks, _support


def _duration(value):
    if (isinstance(value, bool) or not isinstance(value, Real)
            or not math.isfinite(value) or not 1e-9 <= value <= 1e10):
        raise ValueError("expected a finite positive duration in seconds")
    return round(float(value)*1e9)


@dataclass(frozen=True, slots=True)
class TemporalPolicy:
    """Only emit a label after consecutive accepted decisions within a time limit."""
    confirmations: int = 3
    max_gap_s: float = .2
    max_misses: int = 0

    def __post_init__(self):
        _integer("confirmations", self.confirmations)
        _duration(self.max_gap_s)
        _integer("max_misses", self.max_misses, 0)


class _Confirmation:
    def __init__(self, policy):
        self.required = int(policy.confirmations)
        self.max_gap = _duration(policy.max_gap_s)
        self.max_misses = int(policy.max_misses)
        self.reset()

    def reset(self):
        self.label = self.last = None
        self.count = self.misses = 0

    def update(self, decision, now):
        if decision.unknown:
            # A brief dropout can preserve a confirmed track, never a prediction.
            if (self.count < self.required or decision.reason in ("layer_conflict", "local_conflict")
                    or self.misses >= self.max_misses or now - self.last > self.max_gap):
                self.reset()
            else:
                self.misses += 1
            return decision
        self.misses = 0
        if self.label != decision.label or now - self.last > self.max_gap:
            self.count = 0
        if self.last != now or self.count == 0:
            self.count += 1
        self.last = now
        self.label = decision.label
        if self.count < self.required:
            return replace(decision, label=None, reason="pending")
        return decision


class _Patterns:
    """Oldest first. Index only the selected cells, independent of the wiring size."""
    def __init__(self, capacity):
        self.capacity = capacity
        self.rows = {}
        self.cells = {}
        self.next_id = 0

    def remove(self, i):
        for cell in self.rows.pop(i)[3]:
            ids = self.cells[cell]
            ids.remove(i)
            if not ids:
                del self.cells[cell]

    def add(self, stamp, label, group, active):
        if len(self.rows) == self.capacity:
            self.remove(next(iter(self.rows)))
        i = self.next_id
        self.next_id += 1
        self.rows[i] = stamp, label, group, active
        for cell in active:
            self.cells.setdefault(cell, set()).add(i)

    def matches(self, active):
        hits = {}
        for cell in active:
            for i in self.cells.get(cell, ()):
                hits[i] = hits.get(i, 0) + 1
        for i, count in hits.items():
            stamp, label, group, ids = self.rows[i]
            yield i, stamp, label, group, count / math.sqrt(len(ids)*len(active))

    def best(self, active, label, group, threshold):
        choices = ((score, i, stamp) for i, stamp, y, tag, score in self.matches(active)
                   if y == label and tag == group and score >= threshold)
        return max(choices, default=None)


class _Subspace:
    """One signed byte per feature per confirmed pattern. Bases are derived caches."""
    def __init__(self):
        self.vectors = {}
        self.bases = {}

    def remove(self, i, label):
        del self.vectors[i]
        self.bases.pop(label, None)

    def add(self, i, label, features):
        x = np.asarray(features, dtype=np.float64)
        scale = np.max(np.abs(x))
        v = np.rint((x / scale) * 127).astype(np.int8) if scale else np.zeros_like(x, np.int8)
        self.vectors[i] = v
        if label in self.bases:
            basis = self.bases[label]
            row = self._orthogonal(basis, v)
            if row is not None:
                self.bases[label] = np.vstack((basis, row))

    @staticmethod
    def _orthogonal(basis, v):
        # Reorthogonalize to handle duplicate and nearly dependent observations.
        x = v.astype(np.float64)
        for _ in range(2):
            weights = np.einsum("ij,j->i", basis, x)
            x -= np.einsum("i,ij->j", weights, basis)
        length = np.linalg.norm(x)
        return x / length if length > 1e-9 else None

    def prepare(self, rows, label, dim):
        ids = [i for i, (_, y, _, _) in rows.items() if y == label]
        basis = np.empty((min(len(ids), dim), dim))
        rank = 0
        for i in ids:
            row = self._orthogonal(basis[:rank], self.vectors[i])
            if row is not None:
                basis[rank] = row
                rank += 1
                if rank == dim:
                    break
        self.bases[label] = basis[:rank]

    def score(self, rows, label, features):
        x = np.asarray(features, dtype=np.float64)
        scale = np.max(np.abs(x))
        if not scale:
            return 0.
        if label not in self.bases:
            self.prepare(rows, label, len(x))
        x = x / scale
        weights = np.einsum("ij,j->i", self.bases[label], x)
        return min(1., float(np.linalg.norm(weights) / np.linalg.norm(x)))


class DualMemory:
    """Use with FrameProcessor or VideoStream. The short model owns the clock.

    Only successful labeled writes can create, confirm or refresh patterns.
    Save this wrapper to retain both layers and pending confirmations.
    """
    def __init__(self, short, *, half_life_s=120., confirm_after_s=1.,
                 confirm_within_s=60., overlap=.7, capacity=256,
                 policy=RejectionPolicy(.42, .25), min_projection=None, local=None):
        if not isinstance(short, MushroomBody) or short.decay_mode != "time":
            raise ValueError("short must be a time-decayed MushroomBody")
        if not isinstance(policy, RejectionPolicy):
            raise TypeError("expected a RejectionPolicy")
        if isinstance(overlap, bool) or not isinstance(overlap, Real) or not 0 < overlap <= 1:
            raise ValueError("overlap must be in (0, 1]")
        self._half = _duration(half_life_s)
        self._min = _duration(confirm_after_s)
        self._max = _duration(confirm_within_s)
        if self._min > self._max:
            raise ValueError("confirmation interval is empty")
        if .5 ** (1e9/self._half) <= short.decay:
            raise ValueError("long-term half-life must exceed short-term half-life")
        self._overlap = float(overlap)
        self._capacity = _integer("capacity", capacity)
        self._short = short
        self._policy = policy
        if min_projection is not None and (isinstance(min_projection, bool)
                or not isinstance(min_projection, Real) or not 0 < min_projection <= 1):
            raise ValueError("min_projection must be in (0, 1] or None")
        self._projection = None if min_projection is None else float(min_projection)
        if local is not None and not isinstance(local, LocalPolicy):
            raise TypeError("local must be a LocalPolicy or None")
        self._local = local
        self._clear_patterns()

    @property
    def short(self):
        return self._short

    @property
    def policy(self):
        return self._policy

    @property
    def min_projection(self):
        return self._projection

    @property
    def local(self):
        return self._local

    def _clear_patterns(self):
        self._pending = _Patterns(self._capacity)
        self._confirmed = _Patterns(self._capacity)
        self._space = _Subspace() if self._projection is not None else None
        self._landmarks = {}
        self._originals = {}
        self._views = {}

    @property
    def view_count(self):
        return len(self._views)

    def teach_view(self, image, label, *, view_id, group=None):
        """Store an explicitly verified camera view without another KC write or clock tick.

        Reusing (label, group, view_id) refreshes that slot. Eviction is oldest
        first per label. A textureless image never evicts a useful reference.
        """
        if not self.local or not self.local.views_per_label:
            raise ValueError("set LocalPolicy(views_per_label=...) before teaching views")
        label = _integer("label", label, 0)
        if label >= self.short.output_dim:
            raise ValueError("view label out of range")
        key = (label, None if group is None else _group_name(group), _group_name(view_id))
        points = _Encoder(self.local)(np.asarray(image))
        if len(points.xy) < self.local.min_inliers:
            return False
        self._views.pop(key, None)
        keys = [k for k in self._views if k[0] == label]
        if len(keys) >= self.local.views_per_label:
            del self._views[keys[0]]
        self._views[key] = self.short._model.decay_ticks, points
        return True

    def _remove(self, bank, i):
        if self.local and bank is self._confirmed:
            del self._landmarks[i]
            self._originals.pop(i,None)
        if self._space and bank is self._confirmed:
            self._space.remove(i, bank.rows[i][1])
        bank.remove(i)

    def clear_memory(self):
        self.short.clear_memory()
        self._clear_patterns()

    def advance_decay(self, *, seconds):
        self.short.advance_decay(seconds=seconds)

    def forget(self, group):
        group = _group_name(group)
        keys = [key for key in self._views if key[1] == group]
        count = 0 if keys and group not in self.short.groups else self.short.forget(group)
        for key in keys:
            del self._views[key]
        for bank in (self._confirmed, self._pending):
            for i, row in list(bank.rows.items()):
                if row[2] == group:
                    self._remove(bank, i)
        return count

    def stats(self):
        return dict(short=self.short.stats(), pending=len(self._pending.rows),
                    confirmed=len(self._confirmed.rows), capacity=self._capacity,
                    half_life_s=self._half / 1e9)

    def _teach(self, active, label, group, features, landmarks=None, *, augment=None, image=None):
        now = self.short._model.decay_ticks
        label = int(label)
        while self._pending.rows:
            first = next(iter(self._pending.rows))
            if now - self._pending.rows[first][0] <= self._max:
                break
            self._pending.remove(first)
        for bank, event in ((self._confirmed, "refreshed"), (self._pending, "promoted")):
            hit = bank.best(active, label, group, self._overlap)
            if hit is not None:
                _, i, stamp = hit
                if now-stamp < self._min:
                    return "waiting"
                if augment is not None:
                    original = landmarks
                    landmarks = augment(image, landmarks)
                self._remove(bank, i)
                if len(self._confirmed.rows) == self._capacity:
                    self._remove(self._confirmed, next(iter(self._confirmed.rows)))
                if self._space:
                    self._space.add(self._confirmed.next_id, label, features)
                if self.local:
                    self._landmarks[self._confirmed.next_id] = landmarks
                    if augment is not None:
                        self._originals[self._confirmed.next_id] = original
                self._confirmed.add(now, label, group, active)
                return event
        self._pending.add(now, label, group, active)
        return "candidate"

    def _read(self, active, short_decision):
        now = self.short._model.decay_ticks
        scores = np.zeros(self.short.output_dim)
        for _, stamp, label, _, similarity in self._confirmed.matches(active):
            value = similarity * (.5 ** ((now-stamp)/self._half))
            if value > scores[label]:
                scores[label] = value
        if not self._confirmed.rows:
            return scores, short_decision
        long = self.policy._evaluate(scores, scores)
        if long.unknown:
            return scores, short_decision
        if not short_decision.unknown and long.label != short_decision.label:
            return scores, replace(long, label=None, reason="layer_conflict",
                                   confidence=0., conflict=1.)
        return scores, long if long.confidence > short_decision.confidence or short_decision.unknown else short_decision

    def _verify(self, decision, features):
        if self._space is None or decision.unknown:
            return None, decision
        score = self._space.score(self._confirmed.rows, decision.label, features)
        if score + 1e-12 < self._projection:
            return score, replace(decision, label=None, reason="unverified")
        return score, decision

    def _local_read(self, decision, landmarks):
        scores = np.zeros(self.short.output_dim)
        now = self.short._model.decay_ticks
        candidates = []
        fallback = self.local.match_overlap and decision.unknown and decision.reason != "layer_conflict"
        shared = np.zeros_like(scores) if fallback else None

        def compare(points, label, decay):
            if fallback:
                support, partial = _support(landmarks, points, overlap=True)
                shared[label] = max(shared[label], partial * decay)
            else:
                support = _support(landmarks, points)
            scores[label] = max(scores[label], support * decay)
            return support

        bank = self._originals if self.local.multiview else self._landmarks
        for i, (stamp, label, _, _) in self._confirmed.rows.items():
            decay = .5 ** ((now-stamp)/self._half)
            if self.local.max_points * decay <= scores[label]:
                continue
            support = compare(bank[i], label, decay)
            if self.local.multiview and support:
                candidates.append((i,label,decay))
        # Additional descriptors can displace the original nearest neighbours.
        # Never let them weaken a valid match or break an existing tie.
        if (candidates and decision.unknown and decision.reason != "layer_conflict"
                and scores.max() < self.local.min_inliers):
            for i,label,decay in candidates:
                augmented = _support(landmarks, self._landmarks[i])
                scores[label] = max(scores[label], augmented * decay)
        if (decision.unknown and decision.reason != "layer_conflict"
                and scores.max() < self.local.min_inliers):
            for (label, _, _), (stamp, points) in self._views.items():
                decay = .5 ** ((now-stamp)/self._half)
                if len(points.xy)*decay > scores[label]:
                    compare(points, label, decay)
            if fallback:
                np.maximum(scores, shared, out=scores)
        label = int(scores.argmax())
        best = float(scores[label])
        runner = float(np.partition(scores,-2)[-2]) if len(scores) > 1 else 0.
        if (decision.reason == "layer_conflict" or best < self.local.min_inliers
                or best-runner < self.local.min_margin or decision.label == label):
            return scores, decision
        if not decision.unknown:
            return scores, replace(decision, label=None, reason="local_conflict",
                                   conflict=1., confidence=0.)
        coverage = best / len(landmarks.xy)
        conflict = runner / best
        return scores, Decision(label, "local_match", 1-coverage, conflict,
                                coverage * (1-conflict))

    def to_bytes(self):
        short = self.short.to_bytes()
        meta = dict(half_life_s=self._half/1e9, confirm_after_s=self._min/1e9,
                    confirm_within_s=self._max/1e9, overlap=self._overlap,
                    capacity=self._capacity, policy=[float(self.policy.min_familiarity),
                                                     float(self.policy.min_confidence)],
                    pending=list(self._pending.rows.values()), confirmed=list(self._confirmed.rows.values()))
        if self._space:
            meta["min_projection"] = self._projection
            meta["vectors"] = [b64encode(self._space.vectors[i]).decode("ascii")
                               for i in self._confirmed.rows]
        magic = b"MND2" if self._space else b"MND1"
        if self.local:
            magic = b"MND3"
            meta["local"] = asdict(self.local)
            # Keep original MND3 files byte-identical for legacy options.
            defaults = LocalPolicy()
            for key in ("on_demand", "multiview", "retry_frames", "min_global_confidence",
                        "views_per_label", "match_overlap"):
                if meta["local"][key] == getattr(defaults,key):
                    del meta["local"][key]
            if self.local.views_per_label:
                meta["views"] = [[label, group, name, stamp, b64encode(points.pack()).decode("ascii")]
                                 for (label, group, name), (stamp, points) in self._views.items()]
            if self.local.multiview:
                meta["original_counts"] = [len(self._originals[i].xy) for i in self._confirmed.rows]
            meta["landmarks"] = [b64encode(self._landmarks[i].pack()).decode("ascii")
                                 for i in self._confirmed.rows]
        data = magic + struct.pack("<Q", len(short)) + short + json.dumps(
            meta, separators=(",", ":"), allow_nan=False).encode()
        return data + struct.pack("<I", zlib.crc32(data))

    @classmethod
    def from_bytes(cls, data):
        if (not isinstance(data, bytes) or len(data) < 16 or data[:4] not in (b"MND1", b"MND2", b"MND3") or
                zlib.crc32(data[:-4]) != struct.unpack_from("<I", data, -4)[0]):
            raise ValueError("invalid dual checkpoint")
        end = 12 + struct.unpack_from("<Q", data, 4)[0]
        if end >= len(data)-4:
            raise ValueError("truncated dual checkpoint")
        short = MushroomBody.from_bytes(data[12:end])
        try:
            meta = json.loads(data[end:-4])
            rows = [meta.pop(k) for k in ("pending","confirmed")]
            if data[:4] == b"MND3":
                meta["local"] = LocalPolicy(**meta.pop("local"))
                views = meta.pop("views") if meta["local"].views_per_label else []
                landmarks = meta.pop("landmarks")
                if meta["local"].multiview:
                    counts = meta.pop("original_counts")
                    if not isinstance(counts,list) or len(counts) != len(rows[1]):
                        raise ValueError("invalid original landmark counts")
            has_projection = data[:4] == b"MND2" or (data[:4] == b"MND3" and "vectors" in meta)
            vectors = meta.pop("vectors") if has_projection else None
            result = cls(short, policy=RejectionPolicy(*meta.pop("policy")), **meta)
            if bool(result._space) != has_projection:
                raise ValueError("inconsistent projection settings")
            if result.local:
                if not isinstance(views, list) or len(views) > short.output_dim*result.local.views_per_label:
                    raise ValueError("invalid teaching view count")
                per_label = {}
                last = 0
                for record in views:
                    if not isinstance(record, list) or len(record) != 5:
                        raise ValueError("invalid teaching view")
                    label, group, name, stamp, encoded = record
                    if (type(label) is not int or not 0 <= label < short.output_dim
                            or type(stamp) is not int or not last <= stamp <= short._model.decay_ticks):
                        raise ValueError("invalid teaching view label or time")
                    last = stamp
                    key = (label, None if group is None else _group_name(group), _group_name(name))
                    per_label[label] = per_label.get(label, 0) + 1
                    if key in result._views or per_label[label] > result.local.views_per_label:
                        raise ValueError("duplicate or excess teaching view")
                    points = _Landmarks.unpack(b64decode(encoded, validate=True), result.local)
                    if not result.local.min_inliers <= len(points.xy) <= result.local.max_points:
                        raise ValueError("invalid teaching view size")
                    result._views[key] = stamp, points
                if not isinstance(landmarks, list) or len(landmarks) != len(rows[1]):
                    raise ValueError("invalid landmark count")
                for i, encoded in enumerate(landmarks):
                    points = _Landmarks.unpack(b64decode(encoded, validate=True), result.local)
                    result._landmarks[i] = points
                    if result.local.multiview:
                        n = counts[i]
                        if (type(n) is not int or not 0 <= n <= result.local.max_points
                                or not n <= len(points.xy) <= n+result.local.max_points):
                            raise ValueError("invalid original landmark count")
                        result._originals[i] = _Landmarks(points.xy[:n],points.descriptors[:n])
            if result._space:
                if not isinstance(vectors, list) or len(vectors) != len(rows[1]):
                    raise ValueError("invalid vector count")
                for i, encoded in enumerate(vectors):
                    v = np.frombuffer(b64decode(encoded, validate=True), dtype=np.int8)
                    if len(v) != short.input_dim or np.any(v == -128):
                        raise ValueError("invalid feature vector")
                    result._space.vectors[i] = v
            size = len(short.wiring)
            for bank, entries in zip((result._pending, result._confirmed), rows):
                if len(entries) > bank.capacity:
                    raise ValueError("too many patterns")
                last = 0
                for stamp, label, group, active in entries:
                    if (type(stamp) is not int or not last <= stamp <= short._model.decay_ticks
                            or type(label) is not int or not 0 <= label < short.output_dim
                            or not short.min_k <= len(active) <= short.top_k
                            or any(type(i) is not int or not 0 <= i < size for i in active)
                            or len(set(active)) != len(active)):
                        raise ValueError("invalid pattern")
                    if group is not None:
                        _group_name(group)
                    bank.add(stamp, label, group, tuple(active))
                    last = stamp
            if result._space:
                # Pay the reconstruction cost at load time, before the first frame.
                confirmed = result._confirmed.rows
                for y in {row[1] for row in confirmed.values()}:
                    result._space.prepare(confirmed, y, short.input_dim)
            return result
        except (TypeError, KeyError, IndexError, AttributeError, OverflowError) as exc:
            raise ValueError("invalid dual checkpoint") from exc

    def save(self, path):
        path = Path(path)
        with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
            temp = Path(handle.name)
        try:
            temp.write_bytes(self.to_bytes())
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)

    @classmethod
    def load(cls, path):
        return cls.from_bytes(Path(path).read_bytes())
