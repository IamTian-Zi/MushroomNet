from dataclasses import FrozenInstanceError

import numpy as np
import pytest

import mushroomnet as mn
from experiments.rejection import auc, calibrate, four_views, score


def memory(**opts):
    return mn.MushroomBody(8, 8, 1, 4, wiring=np.arange(8).reshape(-1, 1),
                           adaptive_k=False, **opts)


def feature(*ids):
    x = np.zeros(8, dtype=np.float32)
    x[list(ids)] = 1
    return x


X = feature(0, 1, 2, 3)
Y = feature(4, 5, 6, 7)


@pytest.mark.parametrize("rule", ["binary", "count", "decay"])
def test_snapshot_and_no_evidence(rule):
    model = memory(learning_rule=rule)
    state = model.forward(X)
    assert model.predict_label(X) is None
    state.learn(0)
    assert state.unknown and state.reason == "no_evidence"
    assert (state.novelty, state.conflict, state.confidence) == (1, 0, 0)
    assert state.decide(mn.RejectionPolicy(0, 0)).unknown
    assert state.read().tolist() == [1, 0]
    after = model.forward(X)
    assert model.predict_label(X) == 0
    np.testing.assert_equal(model.predict(X), after.output)
    after.coverage[:] = 0
    model.clear_memory()
    assert after.label == 0 and after.reason == "accepted"
    assert after.coverage.tolist() == [1, 0]
    assert after.confidence == 1 and not after.unknown
    assert after.decide() is after.decide()
    with pytest.raises(FrozenInstanceError):
        after.decide().label = 1


def test_familiar_conflict_and_thresholds():
    model = memory(output_dim=3)
    model.learn(X, 2)
    model.learn(feature(0, 1, 2, 7), 1)
    frame = model.forward(X)
    assert frame.output.tolist() == [0, .75, 1]
    assert (frame.novelty, frame.conflict, frame.confidence) == (0, .75, .25)
    assert frame.reason == "low_confidence" and frame.label is None
    assert frame.decide(mn.RejectionPolicy(1, .25)).label == 2
    assert frame.unknown
    model.learn(X, 1)
    tie = model.forward(X)
    assert tie.reason == "tie" and tie.conflict == 1 and tie.novelty == 0
    assert tie.decide(mn.RejectionPolicy(0, 0)).unknown
    assert model.predict_label(X) is None
    assert model.stats()["samples_seen"] == 3


def test_count_magnitude_cannot_fake_coverage():
    model = memory(learning_rule="count")
    for _ in range(20):
        model.learn(feature(0, 4, 5, 6), 0)
    state = model.forward(X)
    assert state.evidence.tolist() == [5, 0]
    assert state.output.tolist() == [1, 0]
    assert state.novelty == .75 and state.reason == "novel"
    model.learn(X, 1)
    state = model.forward(X)
    assert state.novelty == 0
    assert state.confidence == pytest.approx(.2)
    assert state.reason == "low_confidence"


def test_decay_and_single_output():
    model = memory(learning_rule="decay", decay=.5, output_dim=1,
                   policy=mn.RejectionPolicy(.5, .5))
    model.learn(X, 0)
    model.learn(Y, 0)
    assert model.predict_label(X) == 0
    model.learn(Y, 0)
    state = model.forward(X)
    assert state.output.tolist() == [1]
    assert (state.confidence, state.novelty, state.conflict) == (.25, .75, 0)
    assert state.unknown


@pytest.mark.parametrize("rule", ["binary", "count", "decay"])
@pytest.mark.parametrize("adaptive", [True, False])
def test_coverage_matches_effective_weights(rule, adaptive):
    model = memory(learning_rule=rule)
    model.adaptive_k = adaptive
    for x in [X, X, Y, X]:
        model.learn(x, 0)
    model.learn(Y, 1)
    state = model.forward(feature(1, 2, 4, 5))
    weights = model.weights[:, state.active]
    np.testing.assert_allclose(state.coverage, (1 - weights if rule == "binary"
                                               else np.minimum(weights, 1)).mean(axis=1))


@pytest.mark.parametrize("bad", [True, "0", None, -1, 1.01, np.inf, np.nan])
def test_invalid_policy(bad):
    with pytest.raises((TypeError, ValueError)):
        mn.RejectionPolicy(min_confidence=bad)
    with pytest.raises((TypeError, ValueError)):
        mn.RejectionPolicy(min_familiarity=bad)
    if bad is not None:
        with pytest.raises(TypeError):
            memory(policy=bad)
    with pytest.raises(TypeError):
        memory().forward(X).decide("bad")


@pytest.mark.parametrize("rule,f,c", [("binary", .69, .33), ("count", .70, .55), ("decay", .39, .36)])
def test_rule_specific_default(rule, f, c):
    assert memory(learning_rule=rule).policy == mn.RejectionPolicy(f, c)
    custom = mn.RejectionPolicy(0, 0)
    assert memory(learning_rule=rule, policy=custom).policy is custom


def test_experiment_metrics():
    policy = calibrate([(1, .6)] * 20, [(.9, .1), (1, .5)])
    assert policy == dict(min_familiarity=0, min_confidence=.51)
    with pytest.raises(ValueError):
        calibrate([(1, 0)], [(0, 0)])
    rows = [dict(seed=1, scene=1, side=0, offset=0, start=i+1, left=1, right=0,
                 joint=reason, novelty=i/4)
            for i, reason in enumerate(("accepted", "accepted", "novel", "tie"))]
    assert four_views(rows, "joint")["rejected"] == 1
    assert score(rows, "joint", True)["accuracy"] == 1
    assert score(rows[2:], "joint", True)["accuracy"] is None
    assert auc(rows[:2], rows[1:3], "novelty") == .875
