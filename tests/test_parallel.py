"""Device selection, parallel merge boundaries, error reporting and stream ordering."""

import numpy as np
import pytest

import mushroomnet as mn

torch = pytest.importorskip("torch")
from mushroomnet import _cuda
from mushroomnet._tensor import TensorBackend


def test_selection_without_toolkit(monkeypatch):
    m = mn.MushroomBody()
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev: (7, 5))
    monkeypatch.setattr(_cuda, "_library", lambda arch: (None, "no toolkit"))
    monkeypatch.setenv("MUSHROOMNET_CUDA_BACKEND", "auto")
    with pytest.warns(RuntimeWarning, match="no toolkit"):
        assert type(_cuda.make_backend(m, "cpu")) is TensorBackend
    monkeypatch.setenv("MUSHROOMNET_CUDA_BACKEND", "fused")
    with pytest.raises(RuntimeError, match="no toolkit"):
        _cuda.make_backend(m, "cpu")
    with pytest.raises(RuntimeError, match="128"):
        _cuda.make_backend(mn.MushroomBody(top_k=129), "cpu")
    monkeypatch.setenv("MUSHROOMNET_CUDA_BACKEND", "torch")
    assert type(_cuda.make_backend(m, "cpu")) is TensorBackend
    monkeypatch.setenv("MUSHROOMNET_CUDA_BACKEND", "unknown")
    with pytest.raises(ValueError):
        _cuda.make_backend(m, "cpu")


@pytest.fixture
def fused(monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if not _cuda.shutil.which("nvcc") and _cuda.os.environ.get("MUSHROOMNET_CUDA_BACKEND") != "fused":
        pytest.skip("CUDA compiler required")
    monkeypatch.setenv("MUSHROOMNET_CUDA_BACKEND", "fused")


@pytest.mark.parametrize("n,k", [(1,1), (1023,128), (1024,1), (1025,50),
                                  (2049,127), (21003,50), (131073,128)])
def test_stable_merge(fused, n, k):
    rng = np.random.default_rng(92)
    x = rng.integers(-2, 3, size=(9, 31)).astype(np.float64)
    x[0] = -0.
    x[1] = -2.
    x[2, ::2] = 1.e-13
    m = mn.MushroomBody(31, n, 5, k, 8, adaptive_k=False)
    expected = np.stack([m.encode(row) for row in x])
    m.cuda()
    assert m.stats()["cuda_backend"] == "fused"
    with torch.cuda.stream(torch.cuda.Stream()):
        # Produce a noncontiguous tensor on this stream and consume it there.
        values = torch.as_tensor(x.T.copy(), device="cuda").T
        ids = torch.cat(list(m._backend.chunks(m, values)))
        np.testing.assert_array_equal(ids.cpu().numpy(), expected)


def test_bad_features_and_unused_columns(fused):
    m = mn.MushroomBody(4, 1500, 2, 50, 5, wiring=np.zeros((1500,2), dtype=int)).cuda()
    x = np.zeros((6,4))
    x[-1,-1] = np.nan
    with pytest.raises(ValueError, match="finite"):
        m.predict_batch(x)
    x[-1,-1] = 0
    x[-1,0] = np.finfo(float).max
    with pytest.raises(OverflowError):
        m.predict_batch(x)
    assert not m.predict_batch(x[:2]).any()


@pytest.mark.parametrize("rule", ["binary", "count", "decay"])
def test_parallel_training_matches_native(fused, rule):
    rng = np.random.default_rng(7)
    x = rng.standard_normal((73, 36))
    y = np.arange(73) % 9
    a = mn.MushroomBody(36, 25003, 10, 50, 9, learning_rule=rule)
    b = mn.MushroomBody.from_bytes(a.to_bytes()).cuda()
    b._backend.max_elements = 2500
    np.testing.assert_array_equal(a.learn_batch(x, y), b.learn_batch(x, y))
    assert a.to_bytes() == b.to_bytes()
    np.testing.assert_allclose(a.predict_batch(x), b.predict_batch(x), rtol=1e-12, atol=1e-14)
    assert a.to_bytes() == b.cpu().to_bytes()
