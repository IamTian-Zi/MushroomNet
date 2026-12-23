"""Batch scores must match single-frame inference, including selection and readout ties."""

import numpy as np
import pytest

import mushroomnet as mn


@pytest.mark.parametrize("rule", ["binary", "count", "decay"])
@pytest.mark.parametrize("adaptive", [True, False])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_batch_does_not_change_grouped_memory(rule, adaptive, dtype):
    rng = np.random.default_rng(103)
    model = mn.MushroomBody(13, 103, 7, 17, 5, learning_rule=rule, adaptive_k=adaptive)
    x = rng.normal(size=(67, 26)).astype(dtype)[:, ::-2]
    for i, row in enumerate(x[:40]):
        model.learn(row, i % 5, group="A" if i < 20 else "B")
        if i == 19:
            model.consolidate("A")
    x[3] = x[5] = 0
    x[4] = x[6] = 1
    x.setflags(write=False)
    before, groups = model.weights, model.groups
    scores = np.stack([model.predict(row) for row in x])
    for threads, simd in [(0, True), (1, False), (2, True), (3, False), (8, True)]:
        got = model.predict_batch(x, threads=threads, simd=simd)
        assert got.dtype == np.float64
        np.testing.assert_array_equal(got, scores)
    assert model.groups == groups
    assert model.stats()["samples_seen"] == 40
    np.testing.assert_array_equal(model.weights, before)
    assert isinstance(model.simd_available(), bool)


@pytest.mark.parametrize("k", [1, 2, 9, 23])
def test_top_k_against_ordered_sums(k):
    rng = np.random.default_rng(90)
    w = rng.integers(0, 8, size=(23, 11), dtype=np.uint32)
    model = mn.MushroomBody(8, 23, 11, k, wiring=w, adaptive_k=False)
    rows = rng.choice(np.array([1e20, -1e20, 0, 1, -1, 2]), size=(49, 8))
    rows[0] = 1
    rows[-1] = -1
    for i, row in enumerate(rows):
        model.learn(row, i % 2)
        if i == 3:
            break
    scores = []
    for row in rows:
        sums = np.zeros(23)
        for column in w.T:
            sums += row[column]
        ids = np.argsort(-sums, kind="stable")[:k]
        np.testing.assert_array_equal(model.encode(row), ids)
        scores.append(1 - model.weights[:, ids].mean(axis=1))
    np.testing.assert_array_equal(model.predict_batch(rows, threads=3), scores)


@pytest.mark.parametrize("rows", [0, 1, 2, 3, 4, 5, 7, 8, 11, 31, 32, 33])
def test_unaligned_and_short_batches(rows):
    x = np.ndarray((rows, 3), dtype=np.float64, buffer=bytearray(1 + 24*rows), offset=1)
    x.fill(1)
    model = mn.MushroomBody(3, 4, 1, 3, 1)
    model.learn(np.ones(3), 0)
    out = model.predict_batch(x, threads=64)
    assert out.shape == (rows, 1)
    np.testing.assert_array_equal(out, np.ones((rows, 1)))


def test_uint32_wiring():
    model = mn.MushroomBody(65537, 2, 1, 1, wiring=np.array([[0], [65536]]))
    x = np.zeros((8, 65537))
    x[::2, -1] = 1
    model.learn(x[0], 0)
    model.learn(x[1], 1)
    np.testing.assert_array_equal(model.predict_batch(x), np.tile(np.eye(2), (4, 1)))


@pytest.mark.parametrize("dtype", [np.float32, np.float64, ">f4", ">f8"])
def test_preserve_ordered_double_precision_with_non_native_inputs(dtype):
    # Float32 accumulation would lose the middle 1 and incorrectly pick KC 0.
    wiring = np.array([[3, 3, 3], [0, 1, 2]])
    m = mn.MushroomBody(4, 2, 3, 1, wiring=wiring)
    x = np.tile(np.array([2**25, 1, -(2**25), 0], dtype=dtype), (13, 1))
    m.learn(x[0], 1)
    np.testing.assert_array_equal(m.encode(x[0]), [1])
    for simd in (True, False):
        np.testing.assert_array_equal(m.predict_batch(x, threads=2, simd=simd),
                                      np.tile([0., 1.], (13, 1)))


@pytest.mark.parametrize("simd", [True, False])
def test_failed_worker_joins_and_remains_usable(simd):
    m = mn.MushroomBody(1, 4, 2, 2)
    x = np.ones((16, 1))
    x[-1, 0] = np.finfo(np.float64).max
    with pytest.raises(OverflowError):
        m.predict_batch(x, threads=2, simd=simd)
    x[-1, 0] = np.nan
    with pytest.raises(ValueError):
        m.predict_batch(x, threads=2, simd=simd)
    x[-1, 0] = 1
    np.testing.assert_array_equal(m.predict_batch(x, threads=2), np.zeros((16, 2)))


def test_batch_validation():
    m = mn.MushroomBody(2, 4, 1, 2)
    x = np.ones((6, 2))
    for bad in [[], np.ones((2, 2), dtype=int), x.astype(np.float16)]:
        with pytest.raises(TypeError):
            m.predict_batch(bad)
    for bad in [x[0], x.T, x[:, :, None]]:
        with pytest.raises(ValueError):
            m.predict_batch(bad)
    for bad in [True, -1, 1.5, 2**32]:
        with pytest.raises((TypeError, ValueError)):
            m.predict_batch(x, threads=bad)
    with pytest.raises(TypeError):
        m.predict_batch(x, simd=1)
