"""Bounded video ingestion. Only the consumer thread ever accesses the model."""
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import math
from numbers import Integral, Real
from pathlib import Path
from threading import Condition, Event, Thread
from time import perf_counter_ns, sleep

import numpy as np

from . import Decision, ForwardState, MushroomBody, _group_name, _integer
from .dual import DualMemory, TemporalPolicy, _Confirmation
from .local import LocalPolicy, _Demand, _Encoder


def _opencv():
    try:
        import cv2
    except ImportError as exc:
        raise ImportError("Install mushroomnet[video] for capture and Sobel features") from exc
    return cv2


def _array(frame):
    if isinstance(frame, np.ndarray):
        return frame
    if hasattr(frame, "detach"):
        return frame.detach().cpu().numpy()
    raise TypeError("expected a NumPy array or PyTorch tensor")


def sobel_features(frame, *, color="bgr", layout="hwc"):
    """Extract 25 x 30 edge magnitudes. uint8 is scaled by 1/255, floats as supplied."""
    if color not in ("rgb", "bgr") or layout not in ("hwc", "chw"):
        raise ValueError("expected rgb/bgr and hwc/chw")
    image = _array(frame)
    if image.ndim == 3 and layout == "chw":
        image = np.moveaxis(image, 0, -1)
    if image.ndim == 3 and image.shape[-1] == 1:
        image = image[..., 0]
    if not image.size or not (image.ndim == 2 or
                              (image.ndim == 3 and image.shape[-1] == 3)):
        raise ValueError("expected a nonempty grayscale or three-channel image")
    if image.dtype not in (np.uint8, np.float32, np.float64):
        raise TypeError("expected uint8, float32 or float64 pixels")
    cv = _opencv()
    # Reduce the image before converting to float and computing gradients.
    small = cv.resize(image, (32, 27), interpolation=cv.INTER_AREA).astype(np.float32)
    if image.dtype == np.uint8:
        small *= np.float32(1 / 255)
    if image.ndim == 3:
        # Keep the order of floating-point operations identical for RGB and BGR.
        if color == "rgb":
            small = small[..., ::-1]
        small = cv.cvtColor(small, cv.COLOR_BGR2GRAY)
    small = cv.GaussianBlur(small, (3, 3), 0)
    dx = cv.Sobel(small, cv.CV_32F, 1, 0)
    dy = cv.Sobel(small, cv.CV_32F, 0, 1)
    return np.hypot(dx[1:-1, 1:-1], dy[1:-1, 1:-1]).ravel()


@dataclass(frozen=True, slots=True)
class FrameResult:
    """Frame index, pre-write state, decision and monotonic timestamps in nanoseconds."""
    index: int
    state: ForwardState
    decision: Decision
    scheduled_ns: int
    read_started_ns: int
    ready_ns: int
    started_ns: int
    encoded_ns: int
    predicted_ns: int
    finished_ns: int
    write_reason: str = "unlabeled"
    completed_ns: int | None = None
    instant: Decision | None = None
    long_scores: np.ndarray | None = None
    memory_event: str | None = None
    projection: float | None = None
    local_scores: np.ndarray | None = None
    local_reason: str | None = None

    @property
    def total_ms(self):
        """Processing including optional selection and writing, excluding input wait."""
        end = self.finished_ns if self.completed_ns is None else self.completed_ns
        return (end - self.started_ns) / 1e6

    @property
    def latency_ms(self):
        """From scheduled delivery (or read start if unpaced) through decision."""
        return (self.finished_ns - self.scheduled_ns) / 1e6

    @property
    def processing_ms(self):
        return (self.finished_ns - self.started_ns) / 1e6

    @property
    def model_ms(self):
        return (self.predicted_ns - self.encoded_ns) / 1e6


def _interval(rate):
    if rate is None:
        return 0
    if (isinstance(rate, bool) or not isinstance(rate, Real) or not math.isfinite(rate)
            or rate <= 0 or not math.isfinite(1e9 / rate)):
        raise ValueError("rate limit must be finite and positive or None")
    return max(1, int(1e9 / rate))


@dataclass(frozen=True, slots=True)
class KeyframePolicy:
    """Opt-in write filters. Set min_change=0 or history=0 to disable each filter."""
    min_change: float = .12
    history: int = 32
    overlap: float = .8
    refresh_after_s: float | None = None

    def __post_init__(self):
        for name, value in (("min_change", self.min_change), ("overlap", self.overlap)):
            if (isinstance(value, bool) or not isinstance(value, Real)
                    or not 0 <= value <= 1):
                raise ValueError(f"{name} must be in [0, 1]")
        if not self.overlap:
            raise ValueError("overlap must be positive")
        _integer("history", self.history, 0)
        t = self.refresh_after_s
        if t is not None and (isinstance(t, bool) or not isinstance(t, Real)
                              or not math.isfinite(t) or not 1e-9 <= t <= (2**64-1)/1e9):
            raise ValueError("refresh_after_s must be a positive duration in seconds")


class FrameProcessor:
    """Process one image at a time in the caller's thread, without a video container.

    Limits use the monotonic clock at entry, or the caller's nondecreasing
    timestamp_ns for deterministic replay. A skipped input returns None.
    Labels are optional. A supplied label teaches after the pre-write decision.
    """

    def __init__(self, model, *, transform=sobel_features, max_fps=None,
                 max_write_fps=None, keyframes=None, temporal=None):
        if not isinstance(model, (MushroomBody, DualMemory)) or not callable(transform):
            raise TypeError("expected a MushroomBody or DualMemory and a callable transform")
        if temporal is not None and not isinstance(temporal, TemporalPolicy):
            raise TypeError("expected a TemporalPolicy or None")
        self._confirmation = _Confirmation(temporal) if temporal else None
        self._dual = model if isinstance(model, DualMemory) else None
        self._local_encoder = _Encoder(model.local) if self._dual and model.local else None
        self._demand = (_Demand(model.local) if self._local_encoder and model.local.on_demand
                        else None)
        self._body = model.short if self._dual else model
        if keyframes is not None and not isinstance(keyframes, KeyframePolicy):
            raise TypeError("keyframes must be a KeyframePolicy or None")
        self.model = model
        self.transform = transform
        self._policy = keyframes
        self._refresh_ns = (round(keyframes.refresh_after_s * 1e9)
                            if keyframes and keyframes.refresh_after_s is not None else None)
        self._period = _interval(max_fps)
        self._write_period = _interval(max_write_fps)
        self._recent = deque(maxlen=int(keyframes.history) if keyframes else 0)
        self._last_input = self._last_inference = self._last_write = None
        self._clock_index = -1
        self._clock_stamp = None
        self._mode = self._body.decay_mode
        self._anchor = None
        self.received = self.processed = self.rate_limited = 0
        self.write_counts = Counter()

    def reset_history(self):
        """Forget selection history after a route change or external memory edit."""
        self._recent.clear()
        self._anchor = None
        if self._confirmation:
            self._confirmation.reset()
        if self._demand:
            self._demand.reset()

    def _teach(self, state, features, label, group, stamp, source_ns):
        if label is None:
            return "unlabeled"
        label = _integer("label", label, 0)
        if label >= self._body.output_dim:
            raise ValueError("label outside output range")
        if group is not None:
            _group_name(group)
        if self._last_write is not None and stamp - self._last_write < self._write_period:
            return "write_limit"
        policy = self._policy
        key = (group, label)
        # Expire just the deduplication records. Refresh still requires a fresh
        # teaching signal, and the independent maximum write rate takes priority.
        if self._refresh_ns is not None:
            cutoff = source_ns - self._refresh_ns
            if self._anchor is not None and self._anchor[2] <= cutoff:
                self._anchor = None
            while self._recent and self._recent[0][2] <= cutoff:
                self._recent.popleft()
        if policy and policy.min_change:
            # Compare against the last committed view so slow drift accumulates.
            x = np.asarray(features, dtype=np.float64)
            if self._anchor is not None and self._anchor[0] == key:
                ref = self._anchor[1]
                scale = max(np.max(np.abs(x)), np.max(np.abs(ref)))
                if not scale:
                    return "similar"
                a, b = x / scale, ref / scale
                delta = np.linalg.norm(a-b) / max(np.linalg.norm(a), np.linalg.norm(b))
                if delta < policy.min_change:
                    return "similar"
        if self._recent.maxlen:
            active = frozenset(state.active.tolist())
            for old_key, old, _ in reversed(self._recent):
                # Adaptive K can change the size of an otherwise identical set.
                if old_key == key and len(active & old) >= policy.overlap * min(len(active), len(old)):
                    return "duplicate"
        state.learn(label, group=group)
        self._last_write = stamp
        if policy and policy.min_change:
            self._anchor = key, x.copy(), source_ns
        if self._recent.maxlen:
            self._recent.append((key, active, source_ns))
        return "written"

    def process(self, image, *, timestamp_ns=None, label=None, group=None):
        start = perf_counter_ns()
        if timestamp_ns is not None and (isinstance(timestamp_ns, bool)
                                         or not isinstance(timestamp_ns, Integral)
                                         or timestamp_ns < 0):
            raise ValueError("timestamp_ns must be a nonnegative integer")
        stamp = start if timestamp_ns is None else int(timestamp_ns)
        return self._process(self.received, start, start, start, image, start, stamp,
                             label, group)

    def _process(self, index, due, read, ready, image, started, stamp, label, group,
                 source_ns=None):
        if self._last_input is not None and stamp < self._last_input:
            raise ValueError("timestamps must be nondecreasing")
        # Count source-index gaps, including overwritten and rate-limited frames.
        # Only the consumer touches memory. The separate pacing clock remains local.
        if self._mode == "frames":
            self._body._model.advance_decay(index - self._clock_index)
            self._clock_index = index
        elif self._mode == "time":
            now = stamp if source_ns is None else source_ns
            previous = self._clock_stamp
            if previous is None:
                previous = now if source_ns is None else 0
            delta = now - previous
            if delta < 0 or delta > (1 << 64) - 1:
                raise ValueError("invalid elapsed time")
            self._body._model.advance_decay(delta)
            self._clock_stamp = now
        self._last_input = stamp
        self.received += 1
        if self._last_inference is not None and stamp - self._last_inference < self._period:
            self.rate_limited += 1
            return None
        self._last_inference = stamp
        image = _array(image)
        landmarks = local_reason = None
        if self._local_encoder and (self._demand is None or label is not None):
            landmarks = self._local_encoder(image)
        features = _array(self.transform(image))
        encoded = perf_counter_ns()
        state = self._body.forward(features)
        predicted = perf_counter_ns()
        now = stamp if source_ns is None else source_ns
        instant = state.decide()
        scores = event = projection = local_scores = None
        if self._dual:
            active = tuple(state.active.tolist())
            scores, instant = self._dual._read(active, instant)
            projection, instant = self._dual._verify(instant, features)
            if self._local_encoder:
                local_reason = self._demand.reason(instant, features, now) if self._demand else "matched"
                if local_reason == "matched":
                    if landmarks is None:
                        landmarks = self._local_encoder(image)
                    local_scores, instant = self._dual._local_read(instant, landmarks)
                    if self._demand:
                        self._demand.observe(instant, local_scores, features, now)
        decision = self._confirmation.update(instant, now) if self._confirmation else instant
        finished = perf_counter_ns()
        reason = self._teach(state, features, label, group, stamp, now)
        if self._dual and reason == "written":
            if self._demand:
                self._demand.reset()
            augment = (self._local_encoder.reinforce if self._dual.local and
                       self._dual.local.multiview else None)
            event = self._dual._teach(active, label, group, features, landmarks,
                                      augment=augment, image=image)
        self.write_counts[reason] += 1
        self.processed += 1
        return FrameResult(index, state, decision, due, read, ready, started, encoded,
                           predicted, finished, reason, perf_counter_ns(), instant, scores, event,
                           projection, local_scores, local_reason)


class VideoStream:
    """Single-use iterator. Use as a context manager when stopping early.

    source is a camera number, video path, or iterable of NumPy/Torch frames.
    fps=None follows file FPS or the incoming source. fps=0 disables pacing.
    latest=True overwrites at most one pending frame. latest=False pulls on demand
    or prefetches a bounded FIFO. decoder maps each source item to a frame.
    Parallel decoders must be thread-safe. Model calls always stay in order.
    transform receives a NumPy frame and returns a floating-point feature vector.
    The caller may learn from result.state before requesting the next result.
    """

    def __init__(self, model, source, *, fps=None, latest=True, transform=sobel_features,
                 max_fps=None, max_write_fps=None, keyframes=None, labels=None, group=None,
                 temporal=None, prefetch=0, decoder=None, decode_workers=1):
        if isinstance(source, bool):
            raise TypeError("expected a camera index, path or frame iterable")
        if not isinstance(latest, bool) or not callable(transform):
            raise TypeError("latest must be a boolean and transform must be callable")
        self.prefetch = _integer("prefetch", prefetch, 0)
        self.decode_workers = _integer("decode_workers", decode_workers)
        if self.prefetch > 256 or (latest and self.prefetch):
            raise ValueError("prefetch requires latest=False and at most 256 slots")
        if decoder is not None and not callable(decoder):
            raise TypeError("decoder must be callable")
        if self.decode_workers > 1 and (decoder is None or self.decode_workers > min(32,self.prefetch)):
            raise ValueError("parallel decoding needs a decoder and enough FIFO slots (max 32 workers)")
        self.decoder = decoder
        self._queue = deque()
        self._pool = None
        if fps is not None and (isinstance(fps, bool) or not isinstance(fps, Real)
                                or not math.isfinite(fps) or fps < 0):
            raise ValueError("fps must be finite and nonnegative")
        self.model = model
        self.source = source
        self.fps = fps
        self.latest = latest
        self.transform = transform
        self.processor = FrameProcessor(model, transform=transform, max_fps=max_fps,
                                        max_write_fps=max_write_fps, keyframes=keyframes,
                                        temporal=temporal)
        self.labels = labels
        self.group = group
        self.received = self.processed = self.dropped = 0
        self._condition = Condition()
        self._stop = Event()
        self._pending = self._error = self._thread = self._reader = None
        self._done = False

    @property
    def rate_limited(self):
        """Inputs deliberately skipped before feature extraction, excluding overwrites."""
        return self.processor.rate_limited

    @property
    def drop_rate(self):
        """Fraction of successfully read frames overwritten before consumption."""
        return self.dropped / self.received if self.received else 0.0

    def _decode(self, item):
        frame = _array(self.decoder(item))
        return frame, perf_counter_ns()

    def _frames(self):
        capture = None
        frames = None
        camera = isinstance(self.source, int)
        rate = self.fps
        media_rate = None
        try:
            if camera or isinstance(self.source, (str, Path)):
                cv = _opencv()
                capture = cv.VideoCapture(self.source if camera else str(self.source))
                if not capture.isOpened():
                    raise OSError("could not open video source")
                if not camera and rate is None:
                    rate = capture.get(cv.CAP_PROP_FPS)
                    if not math.isfinite(rate) or rate <= 0:
                        raise ValueError("unknown video frame rate, pass fps explicitly")
                if not camera and (self.processor._mode == "time" or
                                   self.processor._confirmation is not None or
                                   self.processor._refresh_ns is not None):
                    # An unpaced file still has a source time line.
                    media_rate = rate or capture.get(cv.CAP_PROP_FPS)
                    if not math.isfinite(media_rate) or media_rate <= 0:
                        raise ValueError("timed memory needs a known video frame rate")
            else:
                frames = iter(self.source)
                media_rate = rate
            origin = perf_counter_ns()
            first_ready = None
            index = 0
            while not self._stop.is_set():
                if rate:
                    due = origin + round(index * 1e9 / rate)
                    # Event.wait can round a short wait to a full scheduler tick
                    # on Windows. Sleep to the absolute deadline without spinning.
                    while (wait := due - perf_counter_ns()) > 0 and not self._stop.is_set():
                        sleep(min(wait / 1e9, .05))
                    if self._stop.is_set():
                        break
                start = perf_counter_ns()
                if capture is not None:
                    ok, frame = capture.read()
                    if not ok:
                        if camera or index == 0:
                            raise OSError("could not read video frame")
                        break
                else:
                    try:
                        frame = next(frames)
                    except StopIteration:
                        break
                    if self.decoder is None:
                        frame = _array(frame)
                if self._pool is not None:
                    # Detach from mutable producer buffers before requesting the next item.
                    if isinstance(frame, (bytearray, memoryview)):
                        frame = bytes(frame)
                    elif not isinstance(frame, bytes):
                        frame = _array(frame).copy()
                    frame = self._pool.submit(self._decode, frame)
                else:
                    if self.decoder is not None:
                        frame, _ = self._decode(frame)
                    if (self.latest or self.prefetch) and (capture is None or self.decoder is not None):
                        frame = frame.copy()
                ready = perf_counter_ns()
                if first_ready is None:
                    first_ready = ready
                source_ns = (round(index * 1e9 / media_rate) if media_rate
                             else ready - first_ready)
                yield index, due if rate else start, start, ready, frame, source_ns
                index += 1
        finally:
            if capture is not None:
                capture.release()
            elif hasattr(frames, "close"):
                frames.close()

    def _produce(self):
        try:
            if self.decode_workers > 1:
                self._pool = ThreadPoolExecutor(self.decode_workers, thread_name_prefix="MushroomNet-decode")
            while not self._stop.is_set():
                if self.prefetch:
                    with self._condition:
                        self._condition.wait_for(lambda: len(self._queue) < self.prefetch
                                                 or self._stop.is_set())
                        if self._stop.is_set():
                            break
                item = next(self._reader, None)
                if item is None:
                    break
                with self._condition:
                    if self._stop.is_set():
                        break
                    self.received += 1
                    if self.prefetch:
                        self._queue.append(item)
                    else:
                        if self._pending is not None:
                            self.dropped += 1
                        self._pending = item
                    self._condition.notify()
        except BaseException as exc:
            self._error = exc
        finally:
            try:
                self._reader.close()
                if self._pool is not None:
                    self._pool.shutdown(wait=True, cancel_futures=self._stop.is_set())
            finally:
                with self._condition:
                    self._done = True
                    self._condition.notify_all()

    def _take(self):
        if self._reader is None:
            self._reader = self._frames()
            if self.latest or self.prefetch:
                self._thread = Thread(target=self._produce, name="MushroomNet-capture", daemon=True)
                self._thread.start()
        if not self.latest and not self.prefetch:
            item = next(self._reader)
            self.received += 1
            return item
        with self._condition:
            self._condition.wait_for(lambda: self._queue or self._pending is not None or self._done
                                     or self._stop.is_set())
            if self._stop.is_set():
                raise StopIteration
            if self._queue:
                item = self._queue.popleft()
                self._condition.notify_all()
            elif self._pending is not None:
                item, self._pending = self._pending, None
            elif self._error is not None:
                raise self._error
            else:
                raise StopIteration
        if self.decode_workers > 1:
            index, due, read, _, future, source_ns = item
            frame, ready = future.result()
            return index, due, read, ready, frame, source_ns
        return item

    def __iter__(self):
        return self

    def __next__(self):
        if self._stop.is_set():
            raise StopIteration
        try:
            while True:
                index, due, read, ready, frame, source_ns = self._take()
                started = perf_counter_ns()
                label = None if self.labels is None else self.labels[index]
                result = self.processor._process(index, due, read, ready, frame,
                                                 started, started, label, self.group, source_ns)
                if result is not None:
                    self.processed += 1
                    return result
        except BaseException:
            self.close()
            raise

    def close(self):
        """Cancel pacing and stop capture. A blocking device read must return to release."""
        self._stop.set()
        with self._condition:
            self._pending = None
            self._queue.clear()
            self._condition.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=1)
        elif self._reader is not None:
            self._reader.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
