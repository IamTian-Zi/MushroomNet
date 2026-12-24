"""Floating-point projection, conservative pruning and stable rank selection."""
import numpy as np
import pytest

import mushroomnet as mn


def compare(m, rows):
    state = m.to_bytes()
    scalar = m.predict_batch(rows, threads=1, simd=False)
    expected = np.stack([m.predict(x) for x in rows])
    np.testing.assert_array_equal(scalar, expected)
    for workers in (1, 3, 0):
        np.testing.assert_array_equal(m.predict_batch(rows, threads=workers), scalar)
    assert m.to_bytes() == state


@pytest.mark.parametrize("rule", ["binary", "count", "decay"])
@pytest.mark.parametrize("adaptive", [True, False])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_float_batch_writes_and_tails(rule, adaptive, dtype):
    rng = np.random.default_rng(83)
    x = rng.normal(size=(259, 128)).astype(dtype)[:, ::2]
    x[8:12] = rng.integers(-16, 17, (4, 64)) / 16
    x[16:24] = 0
    x[28:36] = x[0]
    x[36:40] = -1
    m = mn.MushroomBody(64, 5003, 10, 50, 8, adaptive_k=adaptive, learning_rule=rule)
    m.learn_batch(x[:80], np.arange(80) % 8, group="before")
    clone = mn.MushroomBody.from_bytes(m.to_bytes())
    for n in (2, 4, 7, 8, 9, 12, 15, len(x)):
        compare(m, x[:n])
    scores = m.learn_batch(x[:25], np.arange(25) % 8)
    for i, row in enumerate(x[:25]):
        np.testing.assert_array_equal(scores[i], clone.predict(row))
        clone.learn(row, i % 8)
    assert clone.to_bytes() == m.to_bytes()


@pytest.mark.parametrize("dim,n,k", [
    (64, 1023, 32), (9, 1024, 1), (64, 1055, 16), (64, 4097, 63),
    (64, 8192, 64), (64, 8193, 64), (63, 4087, 65), (65, 5000, 50),
    (750, 5000, 50), (1024, 2048, 8), (1025, 2048, 8),
])
def test_float_order_ties_and_extreme_values(dim, n, k):
    rng = np.random.default_rng(76)
    w = rng.integers(dim, size=(n, 10), dtype=np.uint32)
    w[::4] = w[0]
    w[-1] = dim-1
    m = mn.MushroomBody(dim, n, 10, k, 6, wiring=w, adaptive_k=False)
    rows = rng.normal(size=(28, dim))
    rows[1] *= 2.**900
    rows[2] *= 2.**-950
    rows[3] = np.nextafter(0., 1.)
    rows[4] = rng.choice([1.e100, -1.e100, 0.1, -0.7], size=dim)
    rows[5] = np.where(np.arange(dim) % 2, 0.3, np.nextafter(0.3, 1.))
    rows[6] = -0.1
    rows[6, -1] = -0.2
    rows[7] = -np.abs(rows[7])
    rows[8:16] = rng.choice([0.1, 0.2], size=(8, dim))
    for i, row in enumerate(rows):
        sums = np.zeros(n)
        for column in w.T:
            sums += row[column]
        np.testing.assert_array_equal(m.encode(row), np.argsort(-sums, kind="stable")[:k])
        m.learn(row, i % 6)
    compare(m, rows)


@pytest.mark.parametrize("lane", [0, 7, 8, 11, 12])
def test_float_overflow_never_pruned(lane):
    w = np.zeros((1055, 10), dtype=np.uint32)
    w[-1] = 1
    m = mn.MushroomBody(3, 1055, 10, 50, wiring=w)
    rows = np.tile([0.1, 0.2, 1.0], (13, 1))
    rows[lane, 1] = -np.finfo(float).max
    with pytest.raises(OverflowError):
        m.predict_batch(rows, threads=1)
    with pytest.raises(OverflowError):
        m.predict(rows[lane])
