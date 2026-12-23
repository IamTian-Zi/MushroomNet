"""Exact KC order, fallback and persistence for optimized CPU projection."""
import numpy as np
import pytest

import mushroomnet as mn


def reference(row, wiring, k):
    sums = np.zeros(len(wiring), dtype=np.float64)
    for column in wiring.T:
        sums += row[column]
    return np.argsort(-sums, kind="stable")[:k]


@pytest.mark.parametrize("d,n,k", [
    (1, 512, 512), (31, 513, 1), (64, 5000, 50), (64, 8192, 128),
    (64, 8227, 55), (63, 16535, 8110), (65, 5000, 50), (256, 8201, 128),
    (257, 5105, 5), (64, 511, 12),
])
def test_exact_projection_and_order(d, n, k):
    rng = np.random.default_rng(71)
    w = rng.integers(d, size=(n, 10), dtype=np.uint32)
    w[::13] = w[0]
    w[-1] = d - 1
    m = mn.MushroomBody(d, n, 10, k, wiring=w, adaptive_k=False)
    np.testing.assert_array_equal(m.wiring, w)
    values = rng.integers(-2047, 2048, size=d).astype(float)
    rows = [np.zeros(d), np.full(d, -1.), np.arange(d, dtype=float),
            values, values * 2.**-950, values * 2.**900, rng.normal(size=d),
            np.nextafter(values, np.inf), np.full(d, np.nextafter(0., 1.))]
    for row in rows:
        np.testing.assert_array_equal(m.encode(row), reference(row, w, k))


@pytest.mark.parametrize("rule", ["binary", "count", "decay"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_mixed_batch_and_checkpoint(rule, dtype):
    rng = np.random.default_rng(543)
    rows = rng.integers(-16, 17, (39, 64)).astype(dtype) / 16
    rows[7:15] = rng.normal(size=(8, 64))
    rows[20:25] = 0
    m = mn.MushroomBody(64, 5003, 10, 50, 4, learning_rule=rule, seed=831)
    for i, row in enumerate(rows[:20]):
        m.learn(row, i % 4, group="train")
    data = m.to_bytes()
    clone = mn.MushroomBody.from_bytes(data)
    np.testing.assert_array_equal(clone.wiring, m.wiring)
    expected = np.stack([m.predict(row) for row in rows])
    for threads in (1, 3):
        for simd in (True, False):
            np.testing.assert_array_equal(
                clone.predict_batch(rows, threads=threads, simd=simd), expected)
    assert clone.to_bytes() == data
    for model in (clone, m):
        model.learn(rows[-1], 2)
    assert clone.to_bytes() == m.to_bytes()


def test_rounding_order_and_overflow():
    # A dense matrix would collapse the first two rows into the same counts.
    w = np.full((513, 10), 3, dtype=np.uint32)
    w[0, :3], w[1, :3] = [0, 2, 1], [0, 1, 2]
    m = mn.MushroomBody(4, 513, 10, 1, wiring=w)
    row = np.array([2.**54, -2.**54, 1., 0.])
    np.testing.assert_array_equal(m.encode(row), [1])
    m.learn(row, 1)
    for simd in (True, False):
        rows = np.tile(row, (9, 1))
        np.testing.assert_array_equal(m.predict_batch(rows, simd=simd), np.tile([0., 1.], (9, 1)))
        rows[3, 3] = np.finfo(float).max
        with pytest.raises(OverflowError):
            m.predict_batch(rows, simd=simd)
        with pytest.raises(OverflowError):
            m.encode(rows[3])
