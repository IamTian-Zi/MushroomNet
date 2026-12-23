"""Optional PyTorch adapter with native ordered writes and device inference."""

import numpy as np
try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    raise ModuleNotFoundError(
        'MushroomLayer needs PyTorch. Install it with python -m pip install "torch>=2".',
        name="torch",
    ) from exc
from torch import nn

from . import MushroomBody


def _numpy(tensor):
    if not isinstance(tensor, torch.Tensor):
        raise TypeError("expected a torch.Tensor")
    return tensor.detach().cpu().resolve_conj().resolve_neg().numpy()


class MushroomLayer(nn.Module):
    """Non-differentiable memory head with explicit online updates.

    Call with a feature vector, a feature matrix or a batch of images.
    Scores are float64 on the input device. The supplied memory is shared.
    """

    def __init__(self, memory: MushroomBody):
        super().__init__()
        if not isinstance(memory, MushroomBody):
            raise TypeError("memory must be a MushroomBody")
        self.memory = memory

    @property
    def device(self):
        return torch.device(self.memory.device)

    def _apply(self, fn, recurse=True):
        # Also called when this head is nested inside another nn.Module.
        # A probe follows the requested device without registering a stale
        # buffer when another owner moves the shared memory directly.
        probe = fn(torch.empty(0, device=self.device))
        self.memory.to(probe.device)
        return super()._apply(fn, recurse=recurse)

    def forward(self, x, *, threads=0, simd=True):
        if not isinstance(x, torch.Tensor):
            raise TypeError("expected a torch.Tensor")
        if self.memory._backend is not None:
            if x.dtype not in (torch.uint8, torch.float32, torch.float64):
                raise TypeError("expected float32, float64 or uint8 tensor")
            single = x.ndim == 1
            values = x.detach().unsqueeze(0) if single else x.detach()
            if values.ndim not in (2, 3, 4) or values.shape[1:].numel() != self.memory.input_dim:
                raise ValueError("expected a vector, feature matrix or image batch")
            scores = self.memory._backend.predict(self.memory, values.flatten(1))
            return (scores[0] if single else scores).to(x.device)
        values = _numpy(x)
        single = values.ndim == 1
        if single:
            values = values[None, :]
        rows = self.memory._batch_features(values)
        scores = self.memory.predict_batch(rows, threads=threads, simd=simd)
        return torch.from_numpy(scores[0] if single else scores).to(x.device)

    def fit(self, x, y, *, group=None):
        """Append all labeled rows in order, sharing the NumPy memory's clock."""
        self.memory.fit(_numpy(x), _numpy(y), group=group)
        return self

    def learn_batch(self, x, y, *, group=None):
        """Return the scores seen before each ordered label update."""
        scores = self.memory.learn_batch(_numpy(x), _numpy(y), group=group)
        return torch.from_numpy(scores).to(x.device)

    def get_extra_state(self):
        # An independent tensor keeps state_dict compatible with weights_only=True.
        return torch.from_numpy(np.frombuffer(self.memory.to_bytes(), np.uint8).copy())

    def set_extra_state(self, state):
        if not isinstance(state, torch.Tensor) or state.dtype != torch.uint8 or state.ndim != 1:
            raise ValueError("expected a 1-D uint8 memory checkpoint")
        restored = MushroomBody.from_bytes(_numpy(state).tobytes())
        restored.topk_algorithm = self.memory.topk_algorithm
        self.memory = restored.to(self.device)
