import numpy as np
import pytest

import mushroomnet as mn
from experiments.continual import B_STEPS, adaptation, aggregate, observe


RULES = ("binary", "count", "decay")
X, Y, Z = np.array([[3, 2, 0, 0], [0, 2, 3, 0], [0, 0, 2, 3]], dtype=float)


def memory(rule="binary", *, adaptive=False, decay=.5):
    return mn.MushroomBody(4, 4, 1, 2, wiring=np.arange(4).reshape(-1, 1),
                           learning_rule=rule, adaptive_k=adaptive,
                           decay=decay if rule == "decay" else None)


@pytest.mark.parametrize("rule", RULES)
@pytest.mark.parametrize("adaptive", (True, False))
def test_tagged_writes_match_ordinary_until_consolidated(rule, adaptive):
    plain = memory(rule, adaptive=adaptive)
    tagged = memory(rule, adaptive=adaptive)
    rng = np.random.default_rng(9)
    for i in range(50):
        x = rng.normal(size=4)
        group = (None, "原图", "B")[i % 3]
        plain.learn(x, i % 2)
        tagged.forward(x).learn(i % 2, group=group)
        np.testing.assert_array_equal(plain.weights, tagged.weights)
        np.testing.assert_array_equal(plain.predict(x), tagged.predict(x))
    assert plain.groups == {} and plain.stats()["group_bytes"] == 0
    assert tagged.groups["原图"]["writes"] == 17
    assert tagged.stats()["group_bytes"] > 0
    tagged.clear_memory()
    assert tagged.groups == {} and tagged.stats()["group_bytes"] == 0
    assert tagged.stats()["samples_seen"] == 0


@pytest.mark.parametrize("rule", RULES)
def test_untagged_overlap_and_shared_synapses(rule):
    m = memory(rule)
    m.learn(X, 0)
    m.learn(Y, 0, group="B")
    m.learn(Y, 0, group="B")
    m.learn(Z, 1, group="A")
    m.learn(Z, 0)
    assert m.forget("B") == 2
    expected = [[1, 1, 1, 1], [0, 0, 1, 1]]
    if rule == "decay":
        expected = [[1/16, 1/16, 1, 1], [0, 0, .5, .5]]
    np.testing.assert_equal(1-m.weights if rule == "binary" else m.weights, expected)
    assert m.forget("A") == 1
    assert m.groups == {} and m.stats()["samples_seen"] == 5
    assert not m.stats()["group_bytes"]
    assert m.evidence(Z).tolist() == [1, 0]


@pytest.mark.parametrize("rule", RULES)
def test_priority_is_reversible_and_preserves_hidden_learning(rule):
    m = memory(rule)
    m.learn(X, 0, group="A")
    held = m.forward(X)
    m.consolidate("A")
    m.consolidate("A")
    held.learn(1, group="B")
    assert m.predict_label(X) == 0
    m.consolidate("B")
    assert m.forward(X).reason == "tie"
    m.release("A")
    assert m.predict_label(X) == 1
    m.release("B")
    assert m.forward(X).reason == "tie"
    m.consolidate("A")
    assert m.forget("A") == 1
    assert held.read().tolist() == [0, 1]
    assert held.label == 0
    assert m.predict_label(X) == 1
    assert m.stats()["samples_seen"] == 2
    assert m.forget("B") == 1
    assert m.forward(X).reason == "no_evidence"


@pytest.mark.parametrize("rule", RULES)
def test_new_protected_kcs_and_partial_overlap(rule):
    m = memory(rule)
    m.learn(X, 0, group="A")
    m.consolidate("A")
    m.learn(Y, 1, group="B")
    assert m.evidence(Y).tolist() == [.5, .5]
    m.learn(Z, 0, group="A")
    assert m.evidence(Y).tolist() == [1, 0]
    m.forget("A")
    assert m.evidence(Y).tolist() == [0, .5 if rule == "decay" else 1]
    assert m.groups["B"] == dict(writes=1, synapses=2, consolidated=False)


def test_decay_freeze_and_resume_without_rewinding():
    m = memory("decay")
    m.learn(X, 0, group="A")
    m.learn(Z, 1, group="B")
    m.consolidate("A")
    for _ in range(8):
        m.learn(X, 1, group="B")
    assert m.evidence(X).tolist() == [.5, 0]
    m.release("A")
    assert m.evidence(X).tolist() == [.5, 2-1/128]
    m.learn(Z, 1)
    m.forget("B")
    assert m.evidence(X).tolist() == [.25, 0]
    assert m.stats()["samples_seen"] == 11


def test_zero_decay_does_not_protect_dead_synapses():
    m = memory("decay", decay=0)
    m.learn(X, 0, group="old")
    m.learn(X, 1, group="new")
    m.consolidate("old")
    assert m.predict_label(X) == 1
    m.learn(X, 0, group="old")
    assert m.predict_label(X) == 0
    m.clear_memory()
    m.learn(X, 1)
    assert m.predict_label(X) == 1


@pytest.mark.parametrize("name", ["", "  ", 12, True, b"A"])
def test_invalid_groups_and_labels_do_not_modify_state(name):
    m = memory()
    for fn in (m.consolidate, m.release, m.forget):
        for bad in (name, "missing", None):
            with pytest.raises((TypeError, ValueError)):
                fn(bad)
    with pytest.raises((TypeError, ValueError)):
        m.forward(X).learn(0, group=name)
    with pytest.raises((TypeError, ValueError)):
        m.learn(X, 0, group=name)
    with pytest.raises(ValueError):
        m.learn(X, 2, group="never")
    assert m.groups == {} and m.stats()["samples_seen"] == 0


def test_experiment_retention_uses_original_correct_views():
    m = memory()
    m.learn(X, 0, group="A")
    direction, good, accepted = observe(m, [(0, X), (1, X), (0, Y)])
    assert direction.tolist() == [True, False, True]
    assert good.tolist() == [True, False, False]
    assert accepted.tolist() == [True, True, False]
    row = dict(phase="B", writes=12, group_bytes=0, A_original=2, A_retained=1,
               A_direction=3, A_correct=2, A_accepted=2, B_direction=1, B_correct=1,
               B_accepted=1, C_false_accept=0)
    assert aggregate([row], 3)["B_12"]["A_retention"] == .5
    stages = {f"B_{n}": dict(B_correct=n/192) for n in B_STEPS}
    assert adaptation(stages) == .5


@pytest.mark.parametrize("rule", RULES)
def test_mixed_operations_match_dense_layers(rule):
    """Independent eager reference across overlapping groups, frozen clocks and deletes."""
    model = memory(rule, adaptive=True, decay=.91)
    rng = np.random.default_rng(711)
    traces, frozen = {None: np.zeros((2, 4))}, set()
    for _ in range(300):
        name = ("A", "B", "C", None)[rng.integers(4)]
        op = rng.integers(6)
        if name is None or name not in traces or op < 3:
            frame = model.forward(rng.standard_normal(4))
            label = int(rng.integers(2))
            if rule == "decay":
                for key, w in traces.items():
                    if key not in frozen:
                        w *= .91
            traces.setdefault(name, np.zeros((2, 4)))[label, frame.active] += 1
            frame.learn(label, group=name)
        elif op == 3:
            model.consolidate(name)
            frozen.add(name)
        elif op == 4:
            model.release(name)
            frozen.discard(name)
        else:
            model.forget(name)
            del traces[name]
            frozen.discard(name)
        expected = sum(traces.values())
        if frozen:
            priority = sum(traces[k] for k in frozen)
            expected = np.where(priority.any(axis=0), priority, expected)
        if rule == "binary":
            expected = expected == 0
        np.testing.assert_allclose(model.weights, expected, rtol=1e-12, atol=0)
