import struct
import zlib

import numpy as np
import pytest

import mushroomnet as mn


def compare(a, b, x):
    assert a.to_bytes() == b.to_bytes()
    assert a.groups == b.groups and a.policy == b.policy
    assert a.learning_rule == b.learning_rule and a.decay == b.decay
    for k, v in a.stats().items():
        np.testing.assert_equal(v, b.stats()[k])
    np.testing.assert_array_equal(a.wiring, b.wiring)
    np.testing.assert_array_equal(a.weights, b.weights)
    np.testing.assert_array_equal(a.predict_batch(x), b.predict_batch(x))
    for row in x[:5]:
        f, g = a.forward(row), b.forward(row)
        np.testing.assert_array_equal(f.active, g.active)
        np.testing.assert_array_equal(f.evidence, g.evidence)
        assert f.decide() == g.decide()


@pytest.mark.parametrize("rule", ["binary", "count", "decay"])
@pytest.mark.parametrize("adaptive", [True, False])
def test_restore_then_continue(tmp_path, rule, adaptive):
    rng = np.random.default_rng(1729)
    x = rng.normal(size=(71, 9))
    y = np.arange(len(x)) % 4
    m = mn.MushroomBody(9, 57, 5, 11, 4, learning_rule=rule,
                        decay=.83 if rule == "decay" else None, min_k=3,
                        adaptive_k=adaptive, seed=321, policy=mn.RejectionPolicy(.23, .18),
                        wiring=rng.integers(9, size=(57, 5)))
    path = tmp_path / "记忆.mnet"
    m.save(path)
    compare(m, mn.load(path), x)
    m.fit(x[:8], y[:8]).fit(x[8:20], y[8:20], group="A")
    m.consolidate("A")
    m.fit(x[20:41], y[20:41], group="地图 β")
    m.save(path)
    other = mn.load(path)
    compare(m, other, x)
    for model in (m, other):
        model.adaptive_k = not adaptive
        model.learn_batch(x[41:51], y[41:51], group="地图 β")
        model.release("A")
        model.consolidate("地图 β")
        model.fit(x[51:], y[51:], group="A")
    compare(m, other, x)
    assert m.forget("地图 β") == other.forget("地图 β") == 31
    compare(m, other, x)
    other.clear_memory()
    assert m.stats()["samples_seen"] == len(x)
    assert mn.load(path).stats()["samples_seen"] == 41


@pytest.mark.parametrize("rate", [0., .95, 1.])
def test_empty_consolidated_and_wide_wiring(rate):
    m = mn.MushroomBody(65537, 2, 1, 1, learning_rule="decay", decay=rate,
                        wiring=np.array([[0], [65536]]))
    x = np.zeros((2, 65537))
    x[1, -1] = 1
    m.learn(x[0], 0, group="A")
    m.learn(x[1], 1)
    m.consolidate("A")
    clone = mn.MushroomBody.from_bytes(m.to_bytes())
    clone.learn(x[1], 0, group="A")
    m.learn(x[1], 0, group="A")
    compare(m, clone, x)


def test_bad_checkpoints(tmp_path):
    m = mn.MushroomBody()
    data = m.to_bytes()
    with pytest.raises(FileNotFoundError):
        mn.load(tmp_path / "missing")
    for broken in (b"", data[:12], data[:-1], data[:-10]+b"abc"+data[-7:]):
        with pytest.raises(ValueError):
            mn.MushroomBody.from_bytes(broken)
    for offset, value in [(0, 0), (4, 9), (12, 0xffffffff), (16, 0xffffffff)]:
        changed = bytearray(data[:-4])
        struct.pack_into("<I", changed, offset, value)
        with pytest.raises(ValueError):
            mn.MushroomBody.from_bytes(bytes(changed) + struct.pack("<I", zlib.crc32(changed)))


@pytest.mark.parametrize("rule", ["binary", "count", "decay"])
@pytest.mark.parametrize("adaptive", [True, False])
def test_image_batches_and_ordered_learning(rule, adaptive):
    rng = np.random.default_rng(91)
    images = rng.integers(256, size=(37, 3, 5, 4), dtype=np.uint8).transpose(0, 2, 3, 1)
    labels = np.arange(len(images)) % 3
    models = [mn.MushroomBody(60, 131, 4, 9, 3, learning_rule=rule, adaptive_k=adaptive)
              for _ in range(3)]
    m, ordered, fitted = models
    before = []
    for image, label in zip(images, labels):
        state = m.forward(image.flatten().astype(np.float32))
        before.append(state.output)
        state.learn(label, group="foo")
    result = ordered.learn_batch(images, labels, group="foo")
    np.testing.assert_array_equal(before, result)
    assert fitted.fit(images[:13], labels[:13], group="foo") is fitted
    fitted.fit(images[13:], labels[13:], group="foo")
    assert m.to_bytes() == ordered.to_bytes() == fitted.to_bytes()
    rows = images.reshape(37, -1).astype(np.float32)
    reference = np.stack([m.predict(x) for x in rows])
    for threads, simd in ((0, True), (1, False), (4, True)):
        np.testing.assert_array_equal(reference, m.predict_images(images, threads=threads, simd=simd))
    assert m.predict_images(images[:0]).shape == (0, 3)


def test_batch_validation_before_writing():
    m = mn.MushroomBody(6, 8, 1, 3)
    images = np.ones((2, 2, 3))
    for y in ([0], [0, 2], [0, -1], [0., 1.], [True, False]):
        with pytest.raises((ValueError, TypeError)):
            m.fit(images, y)
    with pytest.raises(ValueError):
        m.predict_images(images[:, 0])
    with pytest.raises(ValueError):
        m.predict_images(images[:, :, :2])
    images[-1, 1, 0] = np.nan
    with pytest.raises(ValueError):
        m.learn_batch(images, [0, 1])
    assert m.stats()["samples_seen"] == 0
