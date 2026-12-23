"""CUDA policy selection and exact CPU/automatic/manual agreement."""
import shutil
import sys

import numpy as np
import pytest

import mushroomnet as mn


def test_preference_is_runtime_only():
    m = mn.MushroomBody(16, 2000)
    assert m.topk_algorithm == "auto" and m.last_topk_algorithm is None
    original = m.to_bytes()
    m.topk_algorithm = "filter"
    assert m.to_bytes() == original and m.adaptive_k
    assert mn.MushroomBody.from_bytes(original).topk_algorithm == "auto"
    for invalid in (False, 1, "manual", None, []):
        with pytest.raises(ValueError):
            m.topk_algorithm = invalid
        assert m.topk_algorithm == "filter"
    with pytest.raises(ValueError, match="64"):
        mn.MushroomBody(top_k=65, topk_algorithm="filter")
    assert mn.MushroomBody(top_k=65, topk_algorithm="radix").topk_algorithm == "radix"


def test_layer_retains_local_policy():
    pytest.importorskip("torch")
    from mushroomnet.torch import MushroomLayer
    a = MushroomLayer(mn.MushroomBody())
    b = MushroomLayer(mn.MushroomBody(topk_algorithm="radix"))
    b.load_state_dict(a.state_dict())
    assert b.memory.topk_algorithm == "radix"


@pytest.fixture
def fused(monkeypatch):
    torch = pytest.importorskip("torch")
    if sys.platform!="linux" or not torch.cuda.is_available() or not shutil.which("nvcc"):
        pytest.skip("requires Linux, CUDA and nvcc")
    monkeypatch.setenv("MUSHROOMNET_CUDA_BACKEND","fused")
    return torch


@pytest.mark.parametrize("k", [1, 31, 50, 64, 65, 128])
def test_distributions_and_partial_tiles(fused, k):
    rng = np.random.default_rng(197)
    x = rng.standard_normal((69,64))
    x[::6] = 0
    x[1::6] = 1
    x[2::6] = rng.integers(0,2,x[2::6].shape)
    x[3::6] = 1 + np.arange(64)*np.finfo(float).eps
    x[4::6] *= 1e-312
    a = mn.MushroomBody(64, 2051, 3, k, 5, adaptive_k=False)
    ref = np.stack([a.encode(row) for row in x])
    b = mn.MushroomBody.from_bytes(a.to_bytes()).cuda()
    b._backend.max_elements = 650
    for mode in (("filter","radix","auto") if k<=64 else ("radix","auto")):
        b.topk_algorithm = mode
        expected = ("mixed" if k<=64 else "radix") if mode=="auto" else mode
        for chunks in (b._backend.training_chunks, b._backend.candidates):
            result = list(chunks(b,x))
            actual = np.stack(result) if result[0].ndim==1 else np.concatenate(result)
            np.testing.assert_array_equal(actual,ref)
            assert b.last_topk_algorithm == expected


@pytest.mark.parametrize("rule", ["binary","count","decay"])
def test_ordered_writes_and_device_tensor(fused, rule):
    torch = fused
    from mushroomnet.torch import MushroomLayer
    a = mn.MushroomBody(64,5000,10,50,5,learning_rule=rule)
    b = mn.MushroomBody.from_bytes(a.to_bytes()).cuda()
    layer = MushroomLayer(b)
    rng = np.random.default_rng(1)
    x = rng.random((65,64)).astype(np.float32)
    y = np.arange(len(x))%5
    for mode in ("radix","filter","auto"):
        b.topk_algorithm = mode
        np.testing.assert_array_equal(a.learn_batch(x,y), b.learn_batch(x,y))
        assert a.to_bytes()==b.to_bytes()
        assert b.last_topk_algorithm == ("filter" if mode=="auto" else mode)
    for values, expected in ((x[:1],"radix"),(x,"filter"),(x>0.5,"radix"),
                             (np.zeros_like(x),"radix"),(np.vstack((x,x*0)),"mixed")):
        data = values.astype(np.float32)
        t = torch.as_tensor(data,device="cuda")
        np.testing.assert_allclose(layer(t).cpu().numpy(),a.predict_batch(data),atol=1e-14,rtol=1e-12)
        assert b.stats()["last_topk_algorithm"] == expected
    assert b.cpu().last_topk_algorithm is None


def test_validation_on_filtered_inputs(fused):
    m = mn.MushroomBody(64,4096,2,50,5,topk_algorithm="filter").cuda()
    x = np.ones((34,64))
    x[0,0] = np.nan
    with pytest.raises(ValueError):
        m.predict_batch(x)
    with pytest.raises(OverflowError):
        m.learn_batch(np.full_like(x,np.finfo(float).max),np.zeros(len(x),dtype=int))
    assert not m.predict_batch(np.zeros_like(x)).any()
