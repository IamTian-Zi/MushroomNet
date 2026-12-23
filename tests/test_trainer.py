import numpy as np
import pytest

import mushroomnet as mn


def memory(rule="count"):
    return mn.MushroomBody(6, 6, 1, 1, 3, wiring=np.arange(6).reshape(-1, 1),
                           learning_rule=rule)


X = np.eye(6, dtype=np.float32)
Y = np.array([0, 0, 0, 0, 1, 2])


@pytest.mark.parametrize("rule", ["binary", "count", "decay"])
def test_standard_is_ordered_fit_and_does_not_replay(rule):
    m, ref = memory(rule), memory(rule)
    seen = []
    t = mn.Trainer(m)
    assert t.fit([(X, Y)], epochs=2, group="a", on_step=seen.append) is t
    for _ in range(2):
        ref.fit(X, Y, group="a")
    assert m.to_bytes() == ref.to_bytes()
    assert seen == list(range(1, 7))*2
    assert t.history == [mn.EpochStats(6, 0, 0, 0, {})]*2


@pytest.mark.parametrize("strategy", mn.Trainer.STRATEGIES[1:])
@pytest.mark.parametrize("rule", ["binary", "count", "decay"])
def test_bounded_replay_and_reproducibility(strategy, rule):
    trainers = [mn.Trainer(memory(rule), strategy, replay_size=3, replay_ratio=1, seed=11)
                for _ in range(2)]
    trainers[0].fit([(X[:2], Y[:2]), (X[2:], Y[2:])], group="B")
    trainers[1].fit(zip(X, Y), group="B")
    assert trainers[0].memory.to_bytes() == trainers[1].memory.to_bytes()
    for t in trainers:
        epoch, = t.history
        assert epoch.observed == epoch.replayed == 6
        assert sum(epoch.replay_counts.values()) == 6
        assert (epoch.buffer_size, epoch.buffer_bytes) == (3, X[:3].nbytes)
        assert t.memory.forget("B") == 12
        t.fit([(X[:1], Y[:1])], group="new")
        assert t.memory.groups["new"]["writes"] == 2
        assert t.history[-1].replay_counts == {0: 1}


def test_balanced_cycles_and_reuses_rare_classes():
    labels = []
    def record(x, y, rng):
        labels.append(y)
        return x, y

    t = mn.Trainer(memory(), "balanced", replay_ratio=1, augment=record).fit([(X, Y)])
    assert t.history[0].replay_counts == {0: 2, 1: 2, 2: 2}
    assert set(labels[:3]) == set(labels[3:]) == {0, 1, 2}


@pytest.mark.parametrize("mode", ["hard", "adaptive"])
def test_error_uses_current_target_margin(mode):
    m = memory()
    for _ in range(4):
        m.learn(X[2], 2)
    t = mn.Trainer(m, mode, replay_ratio=1/6, exploration=0, weights=(1, 0, 0, 0))
    t.fit([(X, Y)])
    assert m.weights[0, 2] == 2
    assert m.weights[2, 2] == 4


def test_novelty_measured_before_write_and_custom_priority():
    m = memory().fit(X[:-1], Y[:-1])
    mn.Trainer(m, "novelty", replay_ratio=1/6).fit([(X, Y)])
    assert m.weights[2, 5] == 2
    captured = []

    def custom(info):
        captured.append(info)
        return info.index

    t = mn.Trainer(memory(), custom, replay_ratio=1/6).fit([(X, Y)])
    assert t.history[0].replay_counts == {2: 1}
    assert len(captured) == 6
    assert captured[-1] == mn.ReplayInfo(5, 2, 0., 1., 0., .75)
    assert captured[0].rarity == 0


def test_augmented_replay_does_not_mutate_original_or_pool():
    x = X[:1].copy().reshape(1, 2, 3)
    repeated = np.repeat(x, 4, axis=0)

    def mirror(image, y, rng):
        assert image.shape == (2, 3)
        assert image[0, 0] == 1
        image[:] = image[:, ::-1]
        return image, 1

    t = mn.Trainer(memory(), "replay", replay_size=1, replay_ratio=1, augment=mirror)
    t.fit([(repeated, Y[:4])])
    np.testing.assert_array_equal(repeated, np.repeat(x, 4, axis=0))
    assert t.memory.weights[0, 0] == t.memory.weights[1, 2] == 4


def test_empty_disabled_and_stream_limit():
    t = mn.Trainer(memory(), "replay", replay_ratio=0)
    t.fit([])
    t.fit(zip(X, Y), max_batches=3)
    assert t.history[0].observed == 0 and t.history[1].buffer_size == 0
    assert t.memory.stats()["samples_seen"] == 3
    with pytest.raises(ValueError):
        t.fit(zip(X, Y), epochs=2)


@pytest.mark.parametrize("kwargs", [
    dict(strategy="unknown"), dict(seed=-1), dict(replay_size=0), dict(replay_ratio=-1),
    dict(replay_ratio=True), dict(exploration=1.1), dict(exploration=float("nan")),
    dict(weights=(1, 2)), dict(weights=(0, 0, 0, 0)), dict(weights=(1, 0, 0, -1)),
    dict(weights=(1, 0, 0, np.inf)), dict(augment=42),
])
def test_invalid_args(kwargs):
    with pytest.raises((TypeError, ValueError)):
        mn.Trainer(memory(), **kwargs)


def test_torch_dataset_loader_and_layer_match():
    torch = pytest.importorskip("torch")
    from mushroomnet.torch import MushroomLayer
    ds = torch.utils.data.TensorDataset(torch.from_numpy(X).reshape(-1, 1, 2, 3),
                                       torch.from_numpy(Y))
    loader = torch.utils.data.DataLoader(ds, batch_size=4)
    for strategy in mn.Trainer.STRATEGIES:
        t = mn.Trainer(memory(), strategy, seed=81)
        u = mn.Trainer(MushroomLayer(memory()), strategy, seed=81)
        t.fit(ds, batch_size=2, epochs=2)
        u.fit(loader, epochs=2)
        assert t.history == u.history
        assert t.memory.to_bytes() == u.memory.to_bytes()


def test_torch_iterable_dataset_with_limit():
    torch = pytest.importorskip("torch")

    class Stream(torch.utils.data.IterableDataset):
        def __iter__(self):
            while True:
                yield X[0], 1

    t = mn.Trainer(memory(), "replay", replay_ratio=.25)
    t.fit(Stream(), batch_size=4, max_batches=3)
    assert t.memory.stats()["samples_seen"] == 15
