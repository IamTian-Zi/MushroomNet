"""Unit-aware clocks, lazy traces, and stream-level invariants."""
import struct
import threading
import zlib

import numpy as np
import pytest

import mushroomnet as mn
import mushroomnet.stream as stream
from mushroomnet.stream import FrameProcessor, KeyframePolicy, VideoStream


X = np.eye(3)


def model(mode="writes", decay=.5):
    return mn.MushroomBody(3, 3, 1, 1, 2, learning_rule="decay", decay=decay,
                           decay_mode=mode, wiring=np.arange(3)[:, None])


@pytest.mark.parametrize("mode", ["frames", "time"])
@pytest.mark.parametrize("rate", [0., .5, 1.])
def test_lazy_aging_and_snapshots(mode, rate):
    m = model(mode, rate)
    step = {"frames": 1} if mode == "frames" else {"seconds": 1}
    m.learn(X[0], 0)
    state = m.forward(X[0])
    rev = m._model.revision
    m.advance_decay(**step)
    assert m._model.revision > rev
    saved = m.to_bytes()
    assert m.evidence(X[0])[0] == rate == state.read_evidence()[0]
    assert state.evidence[0] == 1 and state.coverage[0] == 1
    np.testing.assert_array_equal(m.predict_batch(X), [m.predict(x) for x in X])
    assert saved == m.to_bytes()
    other = mn.MushroomBody.from_bytes(saved)
    assert other.decay_mode == mode and other.to_bytes() == saved
    for item in (m, other):
        item.learn(X[0], 1)
        item.advance_decay(**step)
        np.testing.assert_array_equal(item.evidence(X[0]), [rate**2, rate])
        assert item.stats()["samples_seen"] == 2
    assert m.to_bytes() == other.to_bytes()
    m.clear_memory()
    assert not m.stats()["decay_ticks"] and not m.weights.any()


@pytest.mark.parametrize("mode", ["frames", "time"])
def test_hidden_layers_and_frozen_memory(mode):
    step = {"frames": 1} if mode == "frames" else {"seconds": 1}
    m = model(mode)
    m.learn(X[0], 1)
    m.learn(X[0], 0, group="route")
    m.advance_decay(**step)
    m.consolidate("route")
    m.learn(X[0], 1, group="hidden")
    m.advance_decay(**step)
    np.testing.assert_array_equal(m.evidence(X[0]), [.5, 0])
    restored = mn.MushroomBody.from_bytes(m.to_bytes())
    for b in (m, restored):
        b.release("route")
        np.testing.assert_array_equal(b.evidence(X[0]), [.5, .75])
        b.advance_decay(**step)
        assert b.forget("hidden") == 1
        np.testing.assert_array_equal(b.evidence(X[0]), [.25, .125])
    assert restored.to_bytes() == m.to_bytes()


@pytest.mark.parametrize("mode,ticks,mass", [("writes", 1, 1), ("frames", 5, .5**4),
                                             ("time", 1_000_000_000, .5)])
def test_no_write_and_skipped_images(mode, ticks, mass):
    m = model(mode)
    p = FrameProcessor(m, transform=lambda x:x, keyframes=KeyframePolicy(), max_fps=2)
    reasons = []
    for i in range(5):
        r = p.process(X[0], label=0 if i < 4 else None, timestamp_ns=i*250_000_000)
        reasons.append(r.write_reason if r else None)
    assert reasons == ["written", None, "similar", None, "unlabeled"]
    assert m.stats()["decay_ticks"] == ticks
    assert m.stats()["samples_seen"] == 1
    assert m.weights[0,0] == mass


def test_real_monotonic_clock_and_fractional_seconds(monkeypatch):
    now = [3_000_000_000]
    monkeypatch.setattr(stream, "perf_counter_ns", lambda: now[0])
    m = model("time", .25)
    p = FrameProcessor(m, transform=lambda x:x)
    p.process(X[0], label=1)
    now[0] += 500_000_000
    assert p.process(X[0]).state.evidence[1] == .5
    saved = m.to_bytes()
    now[0] -= 1
    with pytest.raises(ValueError):
        p.process(X[1])
    assert saved == m.to_bytes()


@pytest.mark.parametrize("fps", [30,60,120])
def test_time_is_independent_of_source_rate(fps):
    m = model("time")
    p = FrameProcessor(m, transform=lambda x:x, max_write_fps=1)
    for i in range(2*fps+1):
        p.process(X[0], label=0, timestamp_ns=round(i*1e9/fps))
    assert m.stats()["samples_seen"] == 3
    assert m.stats()["decay_ticks"] == 2_000_000_000
    assert m.weights[0,0] == 1.75


@pytest.mark.parametrize("mode", ["frames", "time"])
def test_overwrites_advance_by_source_index(monkeypatch, mode):
    m = model(mode)
    started, finished = threading.Event(), threading.Event()
    now = [0]
    monkeypatch.setattr(stream, "perf_counter_ns", lambda: now[0])

    def source():
        yield X[0]
        assert started.wait(3)
        for i in range(1, 5):
            now[0] = i*250_000_000
            yield X[0]
        finished.set()

    def transform(x):
        started.set()
        assert finished.wait(3)
        return x

    with VideoStream(m, source(), transform=transform, labels=[0,None,None,None,None]) as s:
        assert [r.index for r in s] == [0,4]
    assert s.dropped == 3
    assert m.weights[0,0] == (.5**4 if mode == "frames" else .5)


def test_unpaced_file_still_uses_source_time(monkeypatch):
    class Capture:
        n = 0

        def isOpened(self):
            return True

        def get(self, prop):
            return 2

        def read(self):
            self.n += 1
            return self.n <= 3, X[0]

        def release(self):
            pass

    monkeypatch.setattr(stream, "_opencv", lambda: type(
        "CV", (), {"VideoCapture": lambda path: Capture(), "CAP_PROP_FPS": 5}))
    m = model("time")
    with VideoStream(m, "demo.avi", latest=False, fps=0, labels=[0,None,None],
                     transform=lambda x:x) as s:
        assert len(list(s)) == 3
    assert m.weights[0,0] == .5


def test_invalid_modes_and_units():
    with pytest.raises(ValueError):
        model("timestamp")
    with pytest.raises(ValueError):
        mn.MushroomBody(learning_rule="count", decay_mode="frames")
    for m, bad in [(model("frames"), dict(seconds=1)), (model("frames"),dict(frames=.1)),
                   (model(),dict(frames=1)), (model("time"),dict(seconds=True)),
                   (model("time"),dict(seconds=np.nan)), (model("time"),dict(seconds=-1))]:
        before = m.to_bytes()
        with pytest.raises(ValueError):
            m.advance_decay(**bad)
        assert before == m.to_bytes()
    m = model("frames")
    m.advance_decay(frames=(1<<64)-1)
    with pytest.raises(OverflowError):
        m.advance_decay(frames=1)


def test_clock_checkpoint_version_and_corruption():
    assert model().to_bytes()[4:8] == struct.pack("<I",1)
    m = model("frames")
    m.advance_decay(frames=5)
    m.learn(X[0],0,group="a")
    data = m.to_bytes()
    assert data[4:8] == struct.pack("<I",2)
    for offset in [54,55]:  # clock mode and elapsed ticks after write count
        broken = bytearray(data[:-4])
        broken[offset] = 0
        with pytest.raises(ValueError):
            mn.MushroomBody.from_bytes(bytes(broken)+struct.pack("<I",zlib.crc32(broken)))


def test_tensor_snapshot_invalidated_without_write():
    pytest.importorskip("torch")
    from mushroomnet._tensor import TensorBackend
    m = model("time")
    m.learn(X[0],0)
    backend = TensorBackend(m,"cpu")
    m.advance_decay(seconds=1)
    backend.refresh(m)
    np.testing.assert_array_equal(backend.weights.numpy(),m.weights)


@pytest.mark.parametrize("history,change", [(32,.12), (32,0), (0,.12)])
def test_refresh_requires_new_teaching_and_honors_write_cap(history, change):
    m = model("time")
    p = FrameProcessor(m, transform=lambda x:x, max_write_fps=1,
                       keyframes=KeyframePolicy(history=history, min_change=change,
                                                refresh_after_s=.5))
    assert p.process(X[0], label=0, timestamp_ns=0).write_reason == "written"
    assert p.process(X[0], label=0, timestamp_ns=500_000_000).write_reason == "write_limit"
    assert p.process(X[0], timestamp_ns=1_000_000_000).write_reason == "unlabeled"
    assert p.process(X[0], label=0, timestamp_ns=2_000_000_000).write_reason == "written"
    assert m.weights[0,0] == 1.25


def test_refresh_expires_individual_records_not_other_labels():
    p = FrameProcessor(model("time"), transform=lambda x:x,
                       keyframes=KeyframePolicy(refresh_after_s=1))
    decisions = [p.process(X[i],label=i,timestamp_ns=t).write_reason for i,t in
                 [(0,0),(1,500_000_000),(0,999_999_999),(0,1_000_000_000),(1,1_000_000_001)]]
    assert decisions == ["written","written","duplicate","written","duplicate"]


@pytest.mark.parametrize("duration", [0, -1, True, np.nan, np.inf])
def test_bad_refresh_duration(duration):
    with pytest.raises(ValueError):
        KeyframePolicy(refresh_after_s=duration)
