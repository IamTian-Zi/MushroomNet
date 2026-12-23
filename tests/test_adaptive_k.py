import numpy as np
from numpy.testing import assert_array_equal
import pytest

import mushroomnet as mn


def identity(**kwargs):
    return mn.MushroomBody(8, 8, 1, 4, 2, wiring=np.arange(8)[:, None], **kwargs)


X = np.arange(8, 0, -1, dtype=float)


@pytest.mark.parametrize("rule", ["binary", "count", "decay"])
def test_default_and_live_switch(rule):
    model = identity(learning_rule=rule)
    assert model.adaptive_k and (model.min_k, model.top_k) == (2, 4)
    first = model.forward(X)
    assert first.k == 4
    first.learn(0)
    saved = model.forward(X)
    assert_array_equal(saved.active, [0, 1])
    assert saved.k == 2
    assert_array_equal(saved.output, model.predict(X))
    assert_array_equal(model.encode(X[::-1]), [7, 6, 5, 4])
    assert_array_equal(model.encode(np.array([4., 3., 0., 0., 2., 1., 0., 0.])), [0, 1, 4])
    weights = model.weights
    model.adaptive_k = False
    assert_array_equal(model.weights, weights)
    assert_array_equal(model.encode(X), [0, 1, 2, 3])
    saved.learn(1)
    assert saved.k == 2 and first.k == 4
    assert saved.read_evidence()[1] == 1
    assert first.read_evidence()[1] == .5
    assert_array_equal(saved.output, [1, 0])
    assert model.stats()["mean_write_k"] == 3
    assert model.stats()["mean_write_ratio"] == 3/8
    assert model.stats()["samples_seen"] == 2
    model.adaptive_k = True
    assert model.forward(X).k == 2
    model.clear_memory()
    assert model.stats()["mean_write_k"] == 0
    assert model.forward(X).k == 4
    assert_array_equal(saved.read(), [0, 0])


def test_custom_floor_degenerate_range_and_rounding():
    for k in (1, 3, 5):
        model = mn.MushroomBody(8, 8, 1, k)
        model.learn(X, 0)
        assert model.forward(X).k == model.min_k == (k+1)//2
    for lower in (1, 3, 4):
        model = identity(min_k=lower)
        model.learn(X, 1)
        assert model.forward(X).k == lower
    model = identity()
    model.learn(X, 0)
    # One familiar candidate removes exactly half a KC before rounding.
    assert model.forward(np.array([4., 0., 0., 0., 3., 2., 1., 0.])).k == 3


def test_familiarity_counts_distinct_evidence_and_ages_on_writes():
    count = identity(learning_rule="count")
    for _ in range(100):
        count.learn(X, 0)
    assert count.forward(np.array([4., 0., 0., 0., 3., 2., 1., 0.])).k == 3
    decay = identity(learning_rule="decay", decay=.5)
    decay.learn(X, 0)
    assert decay.forward(X).k == 2
    decay.learn(X[::-1], 1)
    assert decay.forward(X).k == 3
    decay.learn(X[::-1], 1)
    decay.learn(X[::-1], 1)
    assert decay.forward(X).k == 4


@pytest.mark.parametrize("invalid", [1, 0, "false", None, .3])
def test_invalid_flag(invalid):
    with pytest.raises(TypeError):
        identity(adaptive_k=invalid)
    model = identity()
    with pytest.raises(TypeError):
        model.adaptive_k = invalid
    assert model.adaptive_k


@pytest.mark.parametrize("lower,error", [(5, ValueError), (0, ValueError), (-1, ValueError),
                                          (1.5, TypeError), (True, TypeError)])
def test_invalid_minimum(lower, error):
    with pytest.raises(error):
        identity(min_k=lower)


@pytest.mark.parametrize("rule", ["binary", "count", "decay"])
def test_adaptive_against_independent_coverage(rule):
    model = mn.MushroomBody(8, 40, 2, 9, 3, learning_rule=rule, min_k=3)
    fixed = mn.MushroomBody(8, 40, 2, 9, 3, adaptive_k=False)
    rng = np.random.default_rng(2)
    for i in range(60):
        x = rng.normal(size=8)
        candidates = fixed.encode(x)
        w = model.weights[:, candidates]
        covered = 1 - w if rule == "binary" else np.minimum(1, w)
        fraction = covered.mean(axis=1).max()
        k = 9 - int(np.floor(6*fraction + .5))
        state = model.forward(x)
        assert_array_equal(state.active, candidates[:k])
        assert_array_equal(state.evidence, model.evidence(x))
        assert_array_equal(state.output, model.predict(x))
        state.learn(i % 3)
