import io

import numpy as np
import pytest

import mushroomnet as mn

torch = pytest.importorskip("torch")
from mushroomnet.torch import MushroomLayer


@pytest.mark.parametrize("rule", ["binary", "count", "decay"])
def test_layer_state_dict_and_online_training(rule):
    memory = mn.MushroomBody(20, 100, 5, 12, 3, learning_rule=rule)
    layer = MushroomLayer(memory)
    x = torch.arange(240, dtype=torch.float32).reshape(12, 1, 4, 5).transpose(2, 3)
    y = torch.arange(12) % 3
    assert layer.fit(x[:6], y[:6], group="A") is layer
    memory.consolidate("A")
    snapshot = mn.MushroomBody.from_bytes(memory.to_bytes())
    pre = layer.learn_batch(x[6:], y[6:], group="B")
    np.testing.assert_array_equal(pre.numpy(), snapshot.learn_batch(x[6:].numpy(), y[6:].numpy(), group="B"))
    outputs = layer(x.requires_grad_())
    assert not outputs.requires_grad and outputs.device == x.device
    assert outputs.dtype == torch.float64
    assert torch.equal(outputs[0], layer(x[0].flatten()))
    assert torch.equal(outputs, layer(x.flatten(1)))
    assert torch.equal(outputs, layer(x.detach().to(torch.uint8)))
    stream = io.BytesIO()
    torch.save(layer.state_dict(), stream)
    stream.seek(0)
    restored = MushroomLayer(mn.MushroomBody())
    restored.load_state_dict(torch.load(stream, weights_only=True))
    assert restored.memory.to_bytes() == memory.to_bytes()
    assert torch.equal(outputs, restored(x))
    for body in (memory, restored.memory):
        body.release("A")
        body.forget("B")
    assert restored.memory.to_bytes() == memory.to_bytes()


def test_torch_bad_inputs():
    layer = MushroomLayer(mn.MushroomBody())
    with pytest.raises(TypeError):
        layer(np.ones(750))
    with pytest.raises(ValueError):
        layer(torch.ones(2, 4))
    with pytest.raises(ValueError):
        layer.set_extra_state(torch.zeros(3))
