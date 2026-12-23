"""Verify native candidate batches and CUDA training against ordered writes."""
import numpy as np
import pytest

import mushroomnet as mn


class HostChunks:
    """Use CPU projection to exercise the new ordered consumer on any host."""

    def training_chunks(self, body, rows):
        # Fixed-K source, even when the destination uses adaptive K.
        source = mn.MushroomBody(body.input_dim, body.wiring.shape[0], body.wiring.shape[1],
                                 body.top_k, body.output_dim, wiring=body.wiring, adaptive_k=False)
        for i in range(0, len(rows), 5):
            yield np.stack([source.encode(row) for row in rows[i:i+5]])


def attach(body, device, monkeypatch):
    if device == "host":
        body._backend = HostChunks()
    else:
        torch = pytest.importorskip("torch")
        import shutil
        if not torch.cuda.is_available() or not shutil.which("nvcc"):
            pytest.skip("requires CUDA toolkit")
        monkeypatch.setenv("MUSHROOMNET_CUDA_BACKEND", "fused")
        body.cuda()
        body._backend.max_elements = 315
    return body


@pytest.mark.parametrize("device", ["host", "cuda"])
@pytest.mark.parametrize("rule", ["binary", "count", "decay"])
@pytest.mark.parametrize("strategy", mn.Trainer.STRATEGIES)
def test_ordered_replay(rule, strategy, device, monkeypatch):
    rng = np.random.default_rng(5)
    x = rng.integers(0, 3, (37, 16)).astype(np.float32)
    x[::3] = x[0]
    y = np.arange(len(x)) % 4
    a = mn.MushroomBody(16, 2049, 5, 21, 4, learning_rule=rule)
    b = attach(mn.MushroomBody.from_bytes(a.to_bytes()), device, monkeypatch)
    def train(m):
        return mn.Trainer(m, strategy, replay_size=11, replay_ratio=.85, seed=13).fit(
            [(x[:19], y[:19]), (x[19:], y[19:])], epochs=2, group="a")
    ta, tb = train(a), train(b)
    assert ta.history == tb.history
    assert a.to_bytes() == b.to_bytes()
    for model in (a, b):
        model.consolidate("a")
    np.testing.assert_array_equal(a.learn_batch(x[::-1], y, group="b"),
                                  b.learn_batch(x[::-1], y, group="b"))
    assert a.to_bytes() == b.to_bytes()
    assert b.learn_batch(x[:0], y[:0]).shape == (0, 4)


def test_candidate_validation():
    m = mn.MushroomBody(3, 8, 2, 3)
    ids = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.uint32)
    for bad, labels in [(ids, [1, 2]), (ids[:, :2].copy(), [0, 0]), (ids, [1]),
                        (ids*0, [1, 1]), (ids+8, [0, 1])]:
        with pytest.raises(ValueError):
            m._model.candidate_batch(bad, np.array(labels, dtype=np.uint32), "", True, True, True)
        assert m.stats()["samples_seen"] == 0


def test_cuda_training_bits_and_stream(monkeypatch):
    m = attach(mn.MushroomBody(32, 4097, 1, 19, 3), "cuda", monkeypatch)
    import torch
    rng = np.random.default_rng(17)
    x = rng.integers(0, 16, (31, 32)).astype(float)
    x[0] = 0
    x[1] = 1
    x[2:4] *= -1
    x[4:7] *= np.nextafter(0., 1.)
    x[7:10] = 1 + x[7:10]*np.finfo(float).eps
    x[10:] /= 255
    x.flags.writeable = False
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        backend = m._backend
        ref = np.stack(list(m._candidates(x.copy())))
        got = np.concatenate(list(backend.training_chunks(m, x)))
        np.testing.assert_array_equal(got, ref)
        bad = x.copy()
        bad[-1, 3] = np.nan
        with pytest.raises(ValueError):
            list(backend.training_chunks(m, bad))
        overflow = mn.MushroomBody(32, 4097, 2, 19, 3).cuda()
        with pytest.raises(OverflowError):
            overflow.learn_batch(np.full((3, 32), np.finfo(float).max), np.zeros(3, dtype=int))
        assert overflow.stats()["samples_seen"] == 0
        np.testing.assert_array_equal(np.concatenate(list(backend.training_chunks(m, x))), ref)
