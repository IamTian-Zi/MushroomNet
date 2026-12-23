import subprocess
import sys

import numpy as np
import pytest

import mushroomnet as mn


def test_cpu_never_imports_torch():
    subprocess.run([sys.executable, "-I", "-c", """
import sys
import numpy as np
import mushroomnet as mn
assert 'torch' not in sys.modules
m = mn.MushroomBody(12).to('cpu')
t = mn.Trainer(m, 'adaptive').cpu().fit([(np.eye(12), np.arange(12)%2)])
assert t.device == m.device == 'cpu'
assert mn.MushroomBody.from_bytes(m.to_bytes()).device == 'cpu'
assert 'torch' not in sys.modules
"""], check=True)


def test_device_validation_is_atomic():
    torch = pytest.importorskip("torch")
    m = mn.MushroomBody()
    assert m.to(torch.device("cpu")) is m
    for bad in ("meta", "gpu", "cuda:-1", "cuda:0:1", True, None):
        with pytest.raises(ValueError):
            m.to(bad)
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError, match="CUDA unavailable"):
            m.cuda()
    else:
        with pytest.raises(ValueError):
            m.cuda(torch.cuda.device_count())
    assert m.device == "cpu"


@pytest.fixture(params=["cpu", "cuda"])
def backend(request):
    torch = pytest.importorskip("torch")
    from mushroomnet._tensor import TensorBackend
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")

    def attach(body):
        if request.param == "cuda":
            assert body.cuda(0) is body
            assert body.device == "cuda:0"
        else:
            body._backend = TensorBackend(body, "cpu")
        body._backend.max_elements = 160
        return body
    return attach


@pytest.mark.parametrize("rule", ["binary", "count", "decay"])
@pytest.mark.parametrize("adaptive", [True, False])
def test_device_order_and_lifecycle(backend, rule, adaptive):
    import torch
    from mushroomnet.torch import MushroomLayer
    rng = np.random.default_rng(42)
    a = mn.MushroomBody(12, 77, 7, 11, 4, adaptive_k=adaptive, learning_rule=rule)
    b = backend(mn.MushroomBody.from_bytes(a.to_bytes()))
    layer = MushroomLayer(b)
    x = rng.integers(-2, 3, size=(28, 12)).astype(np.float32)
    x[0] = 0
    y = np.arange(len(x)) % 4
    np.testing.assert_array_equal(b.encode(x[0]), np.arange(11))
    fa, fb = a.forward(x[3]), b.forward(x[3])

    def check():
        assert a.to_bytes() == b.to_bytes()
        expected = a.predict_batch(x)
        np.testing.assert_allclose(b.predict_batch(x), expected, rtol=1e-12, atol=1e-14)
        t = torch.tensor(x, device=layer.device).reshape(-1, 1, 3, 4)
        q = layer(t)
        assert q.device == t.device
        np.testing.assert_allclose(q.cpu().numpy(), expected, rtol=1e-12, atol=1e-14)
        np.testing.assert_array_equal(a.encode(x[1]), b.encode(x[1]))
        np.testing.assert_array_equal(a.evidence(x[2]), b.evidence(x[2]))
        assert b.predict_batch(x[:0]).shape == (0, 4)

    check()
    np.testing.assert_array_equal(a.learn_batch(x, y, group="A"), b.learn_batch(x, y, group="A"))
    check()
    fa.learn(2, group="B")
    fb.learn(2, group="B")
    check()
    for m in (a, b):
        m.consolidate("A")
        m.fit(x[::-1], y, group="B")
    check()
    for m in (a, b):
        m.release("A")
        m.forget("B")
    check()
    old = layer.device
    layer.load_state_dict(layer.state_dict())
    assert layer.device == old and layer.memory.to_bytes() == b.to_bytes()
    a.clear_memory()
    b.clear_memory()
    assert not b.predict_batch(x).any()
    assert b.cpu() is b and b.to_bytes() == a.to_bytes()


@pytest.mark.parametrize("rule", ["binary", "count", "decay"])
def test_device_replay(backend, rule):
    import torch
    from mushroomnet.torch import MushroomLayer
    rng = np.random.default_rng(999)
    x = torch.from_numpy(rng.normal(size=(41, 12)))
    ds = torch.utils.data.TensorDataset(x, torch.arange(len(x)) % 4)
    for mode in mn.Trainer.STRATEGIES:
        a = mn.MushroomBody(12, 77, 4, 11, 4, learning_rule=rule)
        b = backend(mn.MushroomBody.from_bytes(a.to_bytes()))
        t = mn.Trainer(a, mode, replay_size=17).fit(ds, batch_size=6)
        u = mn.Trainer(MushroomLayer(b), mode, replay_size=17).fit(ds, batch_size=11)
        assert t.history == u.history and a.to_bytes() == b.to_bytes()
        assert u.device == b.device
        assert u.cpu() is u and b.device == "cpu"


def test_recursive_to():
    torch = pytest.importorskip("torch")
    from mushroomnet.torch import MushroomLayer
    head = MushroomLayer(mn.MushroomBody())
    net = torch.nn.Sequential(head)
    if torch.cuda.is_available():
        net.to("cuda:0")
        assert head.memory.device == "cuda:0"
        assert head(torch.zeros(750, device="cuda:0")).is_cuda
    net.cpu()
    assert head.memory.device == "cpu"
