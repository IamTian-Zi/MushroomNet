import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest

import mushroomnet as mn


@pytest.fixture
def model():
    return mn.MushroomBody(8, 8, 1, 3, 2, wiring=np.arange(8).reshape(8, 1), adaptive_k=False)


def view(*indices):
    x = np.zeros(8, dtype=np.float32)
    x[list(indices)] = 1
    return x


def test_online_memory(model):
    left, right, query = view(0, 2, 5), view(1, 3, 6), view(0, 2, 6)
    assert_array_equal(model.predict(query), [0, 0])
    assert_array_equal(model.encode(left), [0, 2, 5])
    assert model.encode(left).dtype == np.uint32
    assert model.predict(left).dtype == np.float64
    model.learn(left, np.int64(0))
    assert_array_equal(model.weights, [1 - left, np.ones(8)])
    assert_array_equal(model.predict(left), [1, 0])
    model.learn(right, 1)
    snapshot = model.weights
    model.learn(left, 0)
    for _ in range(2):
        assert_allclose(model.predict(query), [2/3, 1/3])
    assert_array_equal(model.weights, snapshot)
    stats = model.stats()
    assert stats["samples_seen"] == 3
    assert stats["activation_ratio"] == 3/8
    assert stats["storage_bytes"] == 32
    assert_array_equal(stats["saturation"], [3/8, 3/8])
    model.learn(left, 1)
    assert_array_equal(model.predict(left), [1, 1])
    model.clear_memory()
    assert model.stats()["samples_seen"] == 0
    assert_array_equal(model.weights, np.ones((2, 8)))
    assert_array_equal(model.encode(left), [0, 2, 5])


def test_projection_and_array_ownership():
    table = np.array([[0, 0], [1, 0], [2, 1], [1, 2]], dtype=np.int64)
    model = mn.MushroomBody(3, 4, 2, 2, 3, wiring=table[:, ::-1], adaptive_k=False)
    x = np.array([2., 0., 3., 0., 1., 0.])[::2]
    x.flags.writeable = False
    table.fill(1)
    model.wiring.fill(1)
    model.weights.fill(0)
    assert_array_equal(model.encode(x), [1, 0])
    assert_array_equal(model.predict(x), [0, 0, 0])
    model.learn(x, 2)
    assert_array_equal(model.predict(x), [0, 0, 1])
    assert_array_equal(model.encode(np.zeros(3)), [0, 1])
    assert_array_equal(model.encode(np.array([1., 1., 1. + 1e-12])), [2, 3])


@pytest.mark.parametrize("d", [65536, 65537])
def test_index_width(d):
    model = mn.MushroomBody(d, 2, 1, 1, 1, wiring=np.array([[0], [d-1]]))
    x = np.zeros(d)
    x[-1] = 2
    assert_array_equal(model.encode(x), [1])
    assert model.stats()["storage_bytes"] == (6 if d == 65536 else 10)


@pytest.mark.parametrize("kwargs, error", [
    ({"input_dim": -1}, ValueError), ({"kc_dim": 0}, ValueError),
    ({"fan_in": 0}, ValueError), ({"output_dim": 0}, ValueError),
    ({"top_k": 0}, ValueError), ({"top_k": 5001}, ValueError),
    ({"seed": -1}, ValueError), ({"seed": 2**32}, ValueError),
    ({"kc_dim": 3.5}, TypeError), ({"fan_in": True}, TypeError),
    ({"learning_rule": "unknown"}, ValueError),
])
def test_bad_config(kwargs, error):
    with pytest.raises(error):
        mn.MushroomBody(**kwargs)


@pytest.mark.parametrize("table, error", [
    (np.zeros((2, 1)), TypeError), ([[0], [1]], TypeError),
    (np.array([0, 1]), ValueError), (np.array([[0, 1]]), ValueError),
    (np.array([[-1], [1]]), ValueError), (np.array([[2], [1]]), ValueError),
    (np.array([[2**32], [1]], dtype=np.uint64), ValueError),
])
def test_bad_wiring(table, error):
    with pytest.raises(error):
        mn.MushroomBody(2, 2, 1, 1, wiring=table)


@pytest.mark.parametrize("x, error", [
    ([1.] * 8, TypeError), (np.ones(8, dtype=int), TypeError),
    (np.ones(8, dtype=complex), TypeError), (np.ones(8, dtype=np.float16), TypeError),
    (np.zeros((1, 8)), ValueError), (np.zeros(7), ValueError),
    (np.full(8, np.nan), ValueError), (np.full(8, np.inf), ValueError),
])
def test_bad_features(model, x, error):
    for call in (model.encode, model.predict, model.evidence, model.forward, lambda x: model.learn(x, 0)):
        with pytest.raises(error):
            call(x)
    assert model.stats()["samples_seen"] == 0
    assert_array_equal(model.weights, np.ones((2, 8)))


@pytest.mark.parametrize("y, error", [
    (-1, ValueError), (2, ValueError), (2**32, ValueError),
    (True, TypeError), (np.bool_(False), TypeError), (0.5, TypeError), ("1", TypeError),
])
def test_bad_label(model, y, error):
    with pytest.raises(error):
        model.learn(view(0, 1, 2), y)
    state = model.forward(view(0, 1, 2))
    with pytest.raises(error):
        state.learn(y)
    assert model.stats()["samples_seen"] == 0
    assert_array_equal(model.weights, np.ones((2, 8)))


def test_forward_snapshot_and_delayed_writes(model):
    x = view(0, 2, 5)
    first = model.forward(x)
    second = model.forward(view(0, 2, 6))
    assert isinstance(first, mn.ForwardState)
    assert model.stats()["samples_seen"] == 0
    assert_array_equal(first.active, model.encode(x))
    assert_array_equal(first.output, model.predict(x))
    x.fill(0)
    first.active.fill(7)
    first.output.fill(42)
    first.read().fill(5)
    assert_array_equal(first.active, [0, 2, 5])
    assert_array_equal(first.read(), [0, 0])
    second.learn(np.int64(1))
    assert_allclose(first.read(), [0, 2/3])
    first.learn(0)
    first.learn(0)
    assert model.stats()["samples_seen"] == 3
    assert_allclose(second.read(), [2/3, 1])
    assert_array_equal(first.output, [0, 0])
    assert_array_equal(second.output, [0, 0])
    later = model.forward(view(0, 2, 5))
    model.clear_memory()
    assert_allclose(later.output, [1, 2/3])
    assert_array_equal(later.read(), [0, 0])
    first.learn(1)
    assert_array_equal(later.read(), [0, 1])
    assert model.stats()["samples_seen"] == 1


def test_forward_ownership_and_lifetime(model):
    import gc
    import weakref

    other = mn.MushroomBody(8, 8, 1, 3, 2, wiring=model.wiring)
    x = np.arange(16., dtype=np.float64)[::2]
    ref = weakref.ref(x)
    state = model.forward(x)
    assert_array_equal(state.active, [7, 6, 5])
    del x, model
    gc.collect()
    assert ref() is None
    state.learn(1)
    assert_array_equal(state.read(), [0, 1])
    assert_array_equal(other.predict(view(5, 6, 7)), [0, 0])


def test_forward_matches_three_calls_on_every_frame():
    from mushroomnet.visual_homing import training_stream

    legacy, reuse = mn.MushroomBody(adaptive_k=False), mn.MushroomBody(adaptive_k=False)
    for n, (_, _, y, x) in enumerate(training_stream(), 1):
        state = reuse.forward(x)
        assert_array_equal(state.active, legacy.encode(x))
        assert_array_equal(state.output, legacy.predict(x))
        legacy.learn(x, y)
        state.learn(y)
        assert_array_equal(state.read(), legacy.predict(x))
        assert_array_equal(reuse.weights, legacy.weights)
        assert reuse.stats()["samples_seen"] == legacy.stats()["samples_seen"] == n
