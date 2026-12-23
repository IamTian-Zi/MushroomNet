import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest

import mushroomnet as mn


@pytest.mark.parametrize("rule,decay", [
    ("binary", None), ("count", None), ("decay", 0), ("decay", .5),
    ("decay", .95), ("decay", 1),
])
def test_against_dense_reference(rule, decay):
    # Use a full eager update as an independent oracle for lazy decay.
    rng = np.random.default_rng(123)
    model = mn.MushroomBody(7, 13, 3, 4, 3, learning_rule=rule, decay=decay)
    dense = np.zeros((3, 13))
    assert model.weights.dtype == {"binary": np.uint8, "count": np.uint64,
                                   "decay": np.float64}[rule]
    assert model.stats()["storage_bytes"] == 78 + 39 * {"binary": 1, "count": 8, "decay": 16}[rule]

    def expected(ids):
        evidence = dense[:, ids].mean(axis=1)
        if rule == "binary" or not evidence.sum():
            return evidence, evidence
        return evidence, evidence / evidence.sum()

    for i in range(70):
        x = rng.normal(size=7)
        y = int(rng.integers(3))
        state = model.forward(x)
        ids = state.active
        before, scores = expected(ids)
        assert_allclose(state.evidence, before)
        assert_allclose(state.output, scores)
        assert_allclose(model.predict(x), scores)
        assert_allclose(model.evidence(x), before)
        if i % 2:
            state.learn(y)
        else:
            model.learn(x, y)
        if rule == "decay":
            dense *= decay
        if rule == "binary":
            dense[y, ids] = 1
        else:
            dense[y, ids] += 1
        after, scores = expected(ids)
        assert_allclose(state.evidence, before)
        assert_allclose(state.read_evidence(), after)
        assert_allclose(state.read(), scores)
        assert_allclose(model.weights, 1 - dense if rule == "binary" else dense)
        assert_allclose(model.stats()["occupancy"], (dense > 0).mean(axis=1))
        assert model.stats()["samples_seen"] == i + 1
    if rule != "binary":
        assert model.stats()["saturation"] is None
    model.clear_memory()
    assert_array_equal(state.read(), [0, 0, 0])
    assert_array_equal(state.read_evidence(), [0, 0, 0])
    assert model.stats()["samples_seen"] == 0


def test_delayed_feedback_and_failed_writes_do_not_age_memory():
    model = mn.MushroomBody(2, 2, 1, 1, 2, learning_rule="decay", decay=.5,
                            wiring=np.array([[0], [1]]))
    x = np.array([1., 0.])
    old = model.forward(x)
    for _ in range(4):
        model.learn(x[::-1], 0)
    old.learn(1)
    snapshot = model.forward(x)
    old.learn(1)
    with pytest.raises(ValueError):
        old.learn(2)
    with pytest.raises(ValueError):
        model.learn(np.array([np.inf, 1.]), 0)
    snapshot.evidence.fill(42)
    model.weights.fill(42)
    assert_array_equal(old.evidence, [0, 0])
    assert_array_equal(snapshot.evidence, [0, 1])
    assert_array_equal(old.read_evidence(), [0, 1.5])
    assert_array_equal(model.evidence(x[::-1]), [1.875 / 4, 0])
    assert model.stats()["samples_seen"] == 6


@pytest.mark.parametrize("value", [-.01, 1.01, np.inf, np.nan])
def test_invalid_decay(value):
    with pytest.raises(ValueError):
        mn.MushroomBody(learning_rule="decay", decay=value)


@pytest.mark.parametrize("value", [True, "0.9", np.bool_(True)])
def test_decay_type(value):
    with pytest.raises(TypeError):
        mn.MushroomBody(learning_rule="decay", decay=value)


def test_retention_needs_decay_rule():
    with pytest.raises(ValueError):
        mn.MushroomBody(learning_rule="count", decay=.5)


def test_count_not_limited_to_byte_and_decay_default():
    x = np.zeros(750)
    state = mn.MushroomBody(learning_rule="count").forward(x)
    for _ in range(999):
        state.learn(0)
    state.learn(1)
    assert_array_equal(state.read_evidence(), [999, 1])
    assert_allclose(state.read(), [.999, .001])
    assert mn.MushroomBody(learning_rule="decay").decay == .95
