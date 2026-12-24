"""Paired CPU projection must preserve the existing ordered, read-only API."""
import numpy as np
import pytest

import mushroomnet as mn


def check_batch(model, rows):
    state = model.to_bytes()
    expected = np.stack([model.predict(row) for row in rows])
    for threads, simd in ((1, False), (1, True), (3, True), (0, True)):
        got = model.predict_batch(rows, threads=threads, simd=simd)
        np.testing.assert_array_equal(got, expected)
    assert model.to_bytes() == state


@pytest.mark.parametrize("rule", ["binary", "count", "decay"])
@pytest.mark.parametrize("adaptive", [True, False])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_pair_mixed_inputs_and_online_writes(rule, adaptive, dtype):
    rng = np.random.default_rng(24)
    rows = rng.integers(-16, 17, (135, 64)).astype(dtype) / 16
    rows[::9] = 0
    rows[1::9] = -1
    rows[2::9] *= 2.**-60
    rows[4::17] = rng.normal(size=64)
    rows[10::19] = 2.**60
    x = rows[:, ::-1]
    m = mn.MushroomBody(64, 5003, 10, 50, 7, learning_rule=rule, adaptive_k=adaptive)
    m.fit(x[:90], np.arange(90) % 7, group="before")
    ref = mn.MushroomBody.from_bytes(m.to_bytes())
    for n in (2, 3, 4, 6, 7, 135):
        check_batch(m, x[:n])
    labels = np.arange(12) % 7
    np.testing.assert_array_equal(m.learn_batch(x[:12], labels), ref.learn_batch(x[:12], labels))
    assert m.to_bytes() == ref.to_bytes()


@pytest.mark.parametrize("n,k", [
    (511, 17), (512, 1), (513, 16), (543, 17), (544, 32), (545, 33),
    (2048, 48), (4095, 49), (8191, 63), (8192, 64), (8192, 65), (8193, 64),
])
def test_bounds_signed_scores_ties_and_padding(n, k):
    rng = np.random.default_rng(123)
    w = rng.integers(64, size=(n, 10), dtype=np.uint32)
    w[::8] = w[0]
    w[-1] = 63
    m = mn.MushroomBody(64, n, 10, k, 8, wiring=w, adaptive_k=False)
    rows = rng.integers(-2047, 2048, (16, 64)).astype(float)
    rows[0] = rows[1] = rows[2] = 0
    rows[1, -1] = 1
    rows[2, -1] = -1
    rows[3:5] = -2047
    rows[4, -1] = -2046
    rows[5:7] = 2047
    rows[6, -1] = 2046
    rows[7] = np.arange(64) % 2
    rows[8] *= 2.**-950
    rows[9] *= 2.**900
    rows[10, 1] = np.nextafter(0., 1.)
    m.fit(rows, np.arange(len(rows)) % 8)
    check_batch(m, rows)
