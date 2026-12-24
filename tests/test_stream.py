"""Ordered memory, capture lifetime, and bounded latest-frame handoff."""
import threading

import numpy as np
import pytest

import mushroomnet as mn
import mushroomnet.stream as video
from mushroomnet.stream import FrameProcessor, KeyframePolicy, VideoStream, sobel_features


def identity(x):
    return x


def check_result(r, expected):
    np.testing.assert_array_equal(r.state.active, expected.active)
    np.testing.assert_array_equal(r.state.output, expected.output)
    assert r.decision == expected.decide()
    assert (r.scheduled_ns <= r.read_started_ns <= r.ready_ns <= r.started_ns
            <= r.encoded_ns <= r.predicted_ns <= r.finished_ns)
    assert r.latency_ms >= r.processing_ms >= r.model_ms >= 0


@pytest.mark.parametrize("rule", ["binary", "count", "decay"])
@pytest.mark.parametrize("latest", [True, False])
def test_order_and_learning(rule, latest):
    model = mn.MushroomBody(8, 128, 5, 12, 3, learning_rule=rule)
    baseline = mn.MushroomBody.from_bytes(model.to_bytes())
    data = np.random.default_rng(345).normal(size=(81, 8))
    seen = []
    with VideoStream(model, data, latest=latest, transform=identity) as stream:
        for r in stream:
            seen.append(r.index)
            ref = baseline.forward(data[r.index])
            check_result(r, ref)
            r.state.learn(r.index % 3)
            ref.learn(r.index % 3)
    assert seen == sorted(set(seen)) and seen[-1] == len(data)-1
    assert stream.processed == len(seen)
    assert stream.dropped + stream.processed == stream.received == len(data)
    assert stream.drop_rate == (len(data)-len(seen)) / len(data)
    if not latest:
        assert seen == list(range(len(data)))
    assert model.to_bytes() == baseline.to_bytes()
    assert list(stream) == []


def test_pending_replaced_and_source_buffer_reused():
    release, drained = threading.Event(), threading.Event()
    x = np.zeros(4, np.float32)

    def source():
        yield x
        assert release.wait(3)
        for i in range(1, 16):
            x[0] = i
            yield x
        x.fill(-1)
        drained.set()

    values = []

    def transform(row):
        release.set()
        assert drained.wait(3)
        values.append(row[0])
        return row

    m = mn.MushroomBody(4, 16, 2, 3)
    saved = m.to_bytes()
    with VideoStream(m, source(), transform=transform) as s:
        assert [r.index for r in s] == [0, 15]
    assert values == [0, 15]
    assert s.dropped == 14 and s.processed == 2 and m.to_bytes() == saved


@pytest.mark.parametrize("latest", [True, False])
def test_empty_and_read_failure(latest):
    with VideoStream(mn.MushroomBody(), [], latest=latest) as s:
        assert list(s) == [] and s.drop_rate == 0

    def failing():
        yield np.ones(750)
        raise OSError("source error")

    with VideoStream(mn.MushroomBody(), failing(), latest=latest, transform=identity) as s:
        assert next(s).index == 0
        with pytest.raises(OSError, match="source error"):
            next(s)


class Capture:
    def __init__(self):
        self.closed = False
        self.n = 0

    def isOpened(self):
        return True

    def read(self):
        self.n += 1
        return (True, np.ones(750)) if self.n <= 3 else (False, None)

    def release(self):
        self.closed = True


@pytest.mark.parametrize("latest", [True, False])
def test_camera_release_and_cancel(monkeypatch, latest):
    c = Capture()
    monkeypatch.setattr(video, "_opencv", lambda: type("CV", (), {"VideoCapture": lambda i: c}))
    with VideoStream(mn.MushroomBody(), 0, transform=identity, latest=latest, fps=.1) as s:
        assert next(s).index == 0
    assert c.closed
    c = Capture()
    with pytest.raises(OSError, match="read video"):
        list(VideoStream(mn.MushroomBody(), 0, transform=identity, latest=latest))
    assert c.closed
    c = Capture()
    with pytest.raises(ValueError, match="shape"):
        list(VideoStream(mn.MushroomBody(3), 0, latest=latest, transform=identity))
    assert c.closed


@pytest.mark.parametrize("rate", [-1, True, float("nan"), float("inf"), "60"])
def test_invalid_fps(rate):
    with pytest.raises(ValueError):
        VideoStream(mn.MushroomBody(), [], fps=rate)


def test_no_camera_needed_for_features(monkeypatch):
    monkeypatch.setattr(video, "_opencv", lambda: pytest.fail("unexpected OpenCV import"))
    with VideoStream(mn.MushroomBody(), np.ones((3, 750)), latest=False,
                     fps=100, transform=identity) as s:
        results = list(s)
    assert results[-1].scheduled_ns - results[0].scheduled_ns == 20_000_000


def test_shapes_and_color():
    pytest.importorskip("cv2")
    x = np.random.default_rng(1).integers(256, size=(54, 64, 3), dtype=np.uint8)
    expected = sobel_features(x)
    assert expected.shape == (750,) and expected.dtype == np.float32
    np.testing.assert_array_equal(expected, sobel_features(x[..., ::-1], color="rgb"))
    np.testing.assert_array_equal(expected, sobel_features(x.transpose(2, 0, 1), layout="chw"))
    assert not sobel_features(np.ones((33, 40, 1))).any()
    for bad in (x[..., :2], x[:0], x[None]):
        with pytest.raises(ValueError):
            sobel_features(bad)
    with pytest.raises(TypeError):
        sobel_features(x.astype(np.int16))


def test_tensor_input():
    torch = pytest.importorskip("torch")
    data = torch.randn(6, 750, requires_grad=True)
    m = mn.MushroomBody()
    with VideoStream(m, data, transform=identity, latest=False) as s:
        for i, r in enumerate(s):
            check_result(r, m.forward(data[i].detach().numpy()))


@pytest.mark.parametrize("rule", ["binary", "count", "decay"])
def test_sobel_stream_reuses_forward_state(rule):
    pytest.importorskip("cv2")
    data = np.random.default_rng(25).integers(256, size=(40, 72, 96, 3), dtype=np.uint8)
    m = mn.MushroomBody(learning_rule=rule)
    ref = mn.MushroomBody.from_bytes(m.to_bytes())
    with VideoStream(m, data, latest=False) as s:
        for i, r in enumerate(s):
            features = sobel_features(data[i])
            check_result(r, ref.forward(features))
            if i % 3:
                r.state.learn(i % 2, group="route")
                ref.learn(features, i % 2, group="route")
    assert s.processed == len(data)
    assert m.to_bytes() == ref.to_bytes()


def test_video_file(tmp_path):
    cv = pytest.importorskip("cv2")
    path = tmp_path / "clip.avi"
    writer = cv.VideoWriter(str(path), cv.VideoWriter_fourcc(*"MJPG"), 50, (64, 48))
    if not writer.isOpened():
        pytest.skip("MJPG unavailable")
    try:
        for i in range(6):
            x = np.zeros((48, 64, 3), np.uint8)
            x[:, 4*i:4*i+12] = 255
            writer.write(x)
    finally:
        writer.release()
    m = mn.MushroomBody()
    with VideoStream(m, path, latest=False) as s:
        records = list(s)
    assert s.received == len(records) == 6
    assert records[-1].scheduled_ns - records[0].scheduled_ns == 100_000_000
    cap = cv.VideoCapture(str(path))
    try:
        for r in records:
            ok, x = cap.read()
            assert ok
            check_result(r, m.forward(sobel_features(x)))
    finally:
        cap.release()
    with pytest.raises(OSError):
        list(VideoStream(m, tmp_path / "absent.avi"))
    labels = [0, 0, 1, 1, 0, 1]
    ref = mn.MushroomBody.from_bytes(m.to_bytes())
    cap = cv.VideoCapture(str(path))
    try:
        images = [cap.read()[1] for _ in labels]
    finally:
        cap.release()
    with VideoStream(m, path, latest=False, fps=0, labels=labels,
                     keyframes=KeyframePolicy()) as s:
        for r in s:
            features = sobel_features(images[r.index])
            check_result(r, ref.forward(features))
            if r.write_reason == "written":
                ref.learn(features, labels[r.index])
    assert s.processed == 6 and s.processor.write_counts["written"] > 0
    assert m.to_bytes() == ref.to_bytes()


def test_push_limit_before_transform_and_separate_write_limit():
    calls = []
    model = mn.MushroomBody()
    p = FrameProcessor(model, transform=lambda x: calls.append(x) or x, max_fps=30,
                       max_write_fps=10)
    out = [p.process(np.ones(750), timestamp_ns=round(i*1e9/120), label=0)
           for i in range(120)]
    kept = [r for r in out if r is not None]
    assert [r.index for r in kept] == list(range(0, 120, 4))
    assert len(calls) == p.processed == 30 and p.rate_limited == 90
    assert p.write_counts == {"written": 10, "write_limit": 20}
    assert model.stats()["samples_seen"] == 10
    assert kept[0].decision.unknown and kept[0].state.output[0] == 0
    assert all(r.total_ms >= r.processing_ms for r in kept)
    with pytest.raises(ValueError, match="nondecreasing"):
        p.process(np.ones(750), timestamp_ns=0)


@pytest.mark.parametrize("rule", ["binary", "count", "decay"])
def test_keyframes_and_ordered_replay(rule):
    x = np.eye(4, dtype=np.float32)
    m = mn.MushroomBody(4, 4, 1, 1, 2, wiring=np.arange(4)[:, None], learning_rule=rule)
    p = FrameProcessor(m, transform=identity, keyframes=KeyframePolicy(history=3))
    ref = mn.MushroomBody.from_bytes(m.to_bytes())
    for i, y, g, expected in [
        (0, 0, "a", "written"), (0, 0, "a", "similar"), (1, 0, "a", "written"),
        (0, 0, "a", "duplicate"), (0, 1, "a", "written"), (0, 1, "b", "written"),
        (0, 0, "a", "written"), (2, None, None, "unlabeled"),
    ]:
        r = p.process(x[i], label=y, group=g)
        assert r.write_reason == expected
        check_result(r, ref.forward(x[i]))
        if expected == "written":
            ref.learn(x[i], y, group=g)
        assert ref.to_bytes() == m.to_bytes()
    m.forget("a")
    p.reset_history()
    assert p.process(x[0], label=0, group="a").write_reason == "written"


def test_change_uses_last_committed_copy():
    p = FrameProcessor(mn.MushroomBody(), transform=identity,
                       keyframes=KeyframePolicy(history=0, min_change=.2))
    buf = np.zeros(750)
    reasons = []
    for val in (0., 0., 1., 1.1, 1.2, 1.3):
        buf.fill(val)
        reasons.append(p.process(buf, label=0).write_reason)
    assert reasons == ["written", "similar", "written", "similar", "similar", "written"]


def test_overlap_filters_different_features_and_adaptive_k():
    p = FrameProcessor(mn.MushroomBody(), transform=identity,
                       keyframes=KeyframePolicy(min_change=0, history=1, overlap=1))
    a = np.random.default_rng(302).normal(size=750)
    r = p.process(a, label=0)
    s = p.process(a * 2, label=0)
    assert r.state.k >= s.state.k and s.write_reason == "duplicate"
    assert p.process(a, label=1).write_reason == "written"
    assert p.process(a, label=0).write_reason == "written"


@pytest.mark.parametrize("opts", [
    {"min_change": -1}, {"min_change": float("nan")}, {"overlap": 0}, {"overlap": 2},
    {"history": -1}, {"history": 2.5}, {"history": True},
])
def test_invalid_keyframes(opts):
    with pytest.raises((TypeError, ValueError)):
        KeyframePolicy(**opts)


@pytest.mark.parametrize("bad", [True, -1, 0, float("nan"), float("inf"), "30"])
def test_invalid_limit(bad):
    with pytest.raises(ValueError):
        FrameProcessor(mn.MushroomBody(), max_fps=bad)
    with pytest.raises(ValueError):
        VideoStream(mn.MushroomBody(), [], max_write_fps=bad)


def test_stream_rate_limit_and_labels(monkeypatch):
    clock = [0]
    monkeypatch.setattr(video, "perf_counter_ns", lambda: clock[0])

    def source():
        for i in range(8):
            clock[0] = i * 25_000_000
            yield np.ones(750)

    m = mn.MushroomBody()
    with VideoStream(m, source(), transform=identity, latest=False, max_fps=20,
                     labels=[1, 1, 0, 0, 0, 0, 1, 1], group="g",
                     keyframes=KeyframePolicy()) as s:
        results = list(s)
    assert [r.index for r in results] == [0, 2, 4, 6]
    assert [r.write_reason for r in results] == ["written", "written", "similar", "duplicate"]
    assert s.received == s.processed + s.rate_limited + s.dropped == 8
    assert m.forget("g") == 2


def test_invalid_label_cannot_poison_history():
    m = mn.MushroomBody()
    p = FrameProcessor(m, transform=identity, keyframes=KeyframePolicy())
    saved = m.to_bytes()
    with pytest.raises(ValueError):
        p.process(np.ones(750), label=2)
    assert m.to_bytes() == saved
    assert p.process(np.ones(750), label=0).write_reason == "written"


def test_push_tensor_as_image():
    torch = pytest.importorskip("torch")
    pytest.importorskip("cv2")
    x = np.random.default_rng(13).integers(256, size=(90, 90, 3), dtype=np.uint8)
    p = FrameProcessor(mn.MushroomBody(), transform=lambda t: sobel_features(
        t, color="rgb", layout="chw"))
    tensor = torch.from_numpy(x[..., ::-1].copy()).permute(2, 0, 1)
    check_result(p.process(tensor), p.model.forward(sobel_features(x)))


@pytest.mark.parametrize("workers", [1, 2])
def test_fifo_keeps_order_and_clock_with_reused_input(workers):
    data = np.random.default_rng(546).normal(size=(12,8)).astype(np.float32)
    buf = bytearray(32)
    started = threading.Event()

    def source():
        for row in data:
            buf[:] = row.tobytes()
            yield buf

    def decoder(item):
        if workers == 2:
            if item == data[0].tobytes():
                assert started.wait(5)
            else:
                started.set()
        return np.frombuffer(item, np.float32)

    def replay(src, **opts):
        m = mn.MushroomBody(8,128,5,12,3,learning_rule="decay",decay_mode="time")
        with VideoStream(m,src,latest=False,transform=identity,fps=200,
                         labels=np.arange(len(data))%3,**opts) as s:
            results = list(s)
        assert s.processed == s.received == 12 and s.drop_rate == 0
        assert [r.index for r in results] == list(range(12))
        assert all(r.read_started_ns <= r.ready_ns <= r.started_ns for r in results)
        assert s._thread is None or not s._thread.is_alive()
        return m.to_bytes(), [r.decision for r in results]

    assert replay(data) == replay(source(),prefetch=3,decoder=decoder,decode_workers=workers)


def test_fifo_cancellation_and_error():
    m = mn.MushroomBody(4,16,2,3)
    def decode(item):
        if item == b"bad":
            raise ValueError("invalid frame")
        return np.ones(4)
    with VideoStream(m,[b"ok",b"bad",b"ok"],latest=False,prefetch=2,
                     decode_workers=2,decoder=decode,transform=identity) as stream:
        assert next(stream).index == 0
        with pytest.raises(ValueError,match="invalid frame"):
            next(stream)
    assert not stream._thread.is_alive()
    closed = threading.Event()
    def forever():
        try:
            while True:
                yield np.ones(4)
        finally:
            closed.set()
    with VideoStream(m,forever(),latest=False,prefetch=1,transform=identity) as stream:
        assert next(stream).index == 0
    assert closed.wait(2) and not stream._thread.is_alive()
    assert stream.received <= 2


@pytest.mark.parametrize("opts", [dict(prefetch=1),dict(latest=False,prefetch=257),
    dict(decode_workers=0),dict(decoder=True),dict(latest=False,prefetch=2,decode_workers=2),
    dict(latest=False,prefetch=1,decode_workers=2,decoder=identity)])
def test_invalid_fifo(opts):
    with pytest.raises((ValueError,TypeError)):
        VideoStream(mn.MushroomBody(),[],**opts)
