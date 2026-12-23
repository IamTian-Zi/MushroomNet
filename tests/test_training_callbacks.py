"""Check observable training order independently of CUDA availability."""
import numpy as np
import pytest

import mushroomnet as mn


class DeviceStub:
    def __init__(self, body):
        self.fixed = mn.MushroomBody(12, 80, 4, 9, body.output_dim, wiring=body.wiring, adaptive_k=False)
        self.submitted = 0

    def candidates(self, body, rows):
        for row in rows:
            yield self.fixed.encode(row)

    def training_chunks(self, body, rows):
        for start in range(0, len(rows), 7):
            self.submitted += 1
            yield np.stack(list(self.candidates(body, rows[start:start+7])))


@pytest.mark.parametrize("rule", ["binary", "count", "decay"])
@pytest.mark.parametrize("mode", ["callback", "augment", "custom", "single_class"])
def test_visible_order(rule, mode):
    classes = 1 if mode=="single_class" else 3
    x = np.random.default_rng(41).integers(0, 5, (41, 3, 4), dtype=np.uint8)
    y = np.arange(len(x))%classes
    original = x.copy()

    def run(batch):
        m = mn.MushroomBody(12, 80, 4, 9, classes, learning_rule=rule)
        if batch:
            m._backend = DeviceStub(m)
        steps = []
        def callback(step):
            steps.append((step, m.to_bytes()))
            if step in (3, 15):
                m.adaptive_k = step == 15

        def augment(image, label, rng):
            steps.append((label, image.tobytes(), m.to_bytes()))
            image[:, 0] = rng.integers(0, 5, size=3)
            return image, (label+1)%classes

        def priority(info):
            steps.append(info)
            return (info.conflict+info.novelty)*info.rarity

        trainer = mn.Trainer(m, priority if mode=="custom" else "adaptive",
                             augment=augment if mode=="augment" else None, replay_size=13,
                             replay_ratio=.85, seed=11)
        def stream():
            for lo, hi in ((0, 20), (20, 41)):
                steps.append(m.to_bytes())
                yield x[lo:hi], y[lo:hi]
        trainer.fit(stream(), on_step=callback if mode=="callback" else None, group="test")
        if batch:
            assert m._backend.submitted == (0 if mode=="callback" else 6)
        return trainer.history, steps, m.to_bytes()

    assert run(True) == run(False)
    np.testing.assert_array_equal(x, original)


def test_replay_larger_than_native_chunk():
    rng = np.random.default_rng(1)
    x = rng.random((1061, 12))
    y = np.arange(len(x))%3
    a, b = [mn.MushroomBody(12, 80, 4, 9, 3, learning_rule="decay") for _ in range(2)]
    b._backend = DeviceStub(b)
    def train(m):
        return mn.Trainer(m, "adaptive", replay_ratio=1, replay_size=1047).fit([(x,y)]).history
    assert train(a) == train(b)
    assert a.to_bytes() == b.to_bytes()
