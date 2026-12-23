"""Optional Linux CUDA acceleration. No compiler or torch dependency on CPU."""

import ctypes
from functools import lru_cache
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import warnings

import numpy as np
import torch

from ._tensor import TensorBackend


@lru_cache(maxsize=None)
def _library(capability):
    """Compile once per process and GPU architecture, outside the source tree."""
    compiler = shutil.which("nvcc")
    if sys.platform != "linux" or not compiler:
        return None, "requires Linux and nvcc on PATH"
    source = Path(__file__).with_name("parallel.cu")
    with tempfile.TemporaryDirectory(prefix="mushroomnet-cuda-") as folder:
        dest = Path(folder) / "parallel.so"
        try:
            subprocess.run([compiler, "-std=c++17", "-O3", "--shared", "-Xcompiler", "-fPIC",
                            "-arch=sm_%d%d" % capability, str(source), "-o", str(dest)],
                           cwd=folder, check=True, capture_output=True, text=True, timeout=180)
            lib = ctypes.CDLL(str(dest))
        except (OSError, subprocess.SubprocessError) as exc:
            return None, (getattr(exc, "stderr", None) or str(exc))[-1800:]
    for fn, pointers in ((lib.mn_select, 6), (lib.mn_read, 4)):
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p]*pointers + [ctypes.c_int]*6
    return lib, None


def make_backend(body, device):
    mode = os.environ.get("MUSHROOMNET_CUDA_BACKEND", "auto")
    if mode not in ("auto", "torch", "fused"):
        raise ValueError("MUSHROOMNET_CUDA_BACKEND must be auto, torch or fused")
    if mode == "torch":
        return TensorBackend(body, device)
    if body.top_k > 128 or body.output_dim > 128 or body.input_dim >= 2**31:
        lib, reason = None, "requires K and output_dim <= 128 and int32 feature indices"
    else:
        lib, reason = _library(torch.cuda.get_device_capability(device))
    if lib is None:
        if mode == "fused":
            raise RuntimeError(f"Fused CUDA backend unavailable: {reason}")
        warnings.warn(f"Using PyTorch CUDA fallback: {reason}", RuntimeWarning, stacklevel=3)
        return TensorBackend(body, device)
    return ParallelBackend(body, device, lib)


def _launch(fn, stream, tensors, *sizes):
    code = fn(stream, *(t.data_ptr() for t in tensors), *sizes)
    if code:
        raise RuntimeError(f"{fn.__name__} CUDA launch error {code}")


class ParallelBackend(TensorBackend):
    # Maximum number of intermediate winners, not a limit on input KC scores.
    tile = 1024
    _routes = 0

    @property
    def last_algorithm(self):
        return {0: None, 4: "radix", 8: "filter", 12: "mixed"}[self._routes]

    def _policy(self, body, rows):
        # 0 is reserved for the stable merge. Avoid a sampling kernel for
        # short calls, small tiles, low feature counts, and unsupported K.
        mode = body.topk_algorithm
        if mode == "auto" and (body.top_k > 64 or self.n < self.tile or
                               body.input_dim < 5 or len(rows)*self.n < 131072):
            mode = "radix"
        policy = {"auto": 1, "radix": 4, "filter": 8}[mode]
        self._routes = 0 if policy == 1 or not len(rows) else policy
        return policy

    def __init__(self, body, device, lib):
        self.device = torch.device(device)
        self.lib = lib
        self.table = torch.as_tensor(body.wiring.T.copy().astype("int32"), device=self.device)
        self.fan, self.n = self.table.shape
        if self.n >= 2**31-1024 or self.fan >= 2**31:
            raise ValueError("projection dimensions exceed CUDA int32 indexing")
        self.revision = None
        self.refresh(body)

    @property
    def storage_bytes(self):
        return sum(t.numel()*t.element_size() for t in (self.table, self.weights))

    def _select(self, x, k, policy, *, training=False):
        rows, d = x.shape
        err = torch.zeros(1 + (rows if policy == 1 else 0), dtype=torch.int32, device=self.device)
        stream = torch.cuda.current_stream(self.device).cuda_stream
        width, stride, keys, ids = self.n, self.tile, x, self.table
        project = True
        while True:
            blocks = (width+stride-1)//stride
            shape = (rows, blocks*k)
            out = torch.empty(shape, device=self.device, dtype=torch.float64)
            winners = torch.empty(shape, device=self.device, dtype=torch.int32)
            _launch(self.lib.mn_select, stream, (keys, ids, out, winners, err),
                    rows, width, d, self.fan, k, policy if project else 0)
            if blocks == 1:
                break
            width, stride = blocks*k, (self.tile//k)*k
            keys, ids, project = out, winners, False
        if training:
            return winners, err[:1]
        self._check(err[0].item())
        return winners

    def _check(self, code):
        if code & 1:
            raise ValueError("expected finite features")
        if code & 2:
            raise OverflowError("non-finite KC sum")
        self._routes |= code & 12

    def _submit(self, rows, k, policy):
        with torch.cuda.device(self.device):
            stream = torch.cuda.current_stream(self.device)
            host = torch.from_numpy(rows.copy() if not rows.flags.writeable else rows)
            x = host.pin_memory().to(self.device, dtype=torch.float64, non_blocking=True)
            ids, err = self._select(x, k, policy, training=True)
            result = torch.empty(ids.numel()+1, dtype=torch.int32, pin_memory=True, device="cpu")
            result[:-1].view_as(ids).copy_(ids, non_blocking=True)
            result[-1:].copy_(err, non_blocking=True)
            return stream.record_event(), result

    def training_chunks(self, body, rows):
        """Queue one extra projection before consuming each ordered host batch."""
        k = body.top_k
        size = self._chunk_size(body)
        policy = self._policy(body, rows)
        pending = None
        for start in range(0, len(rows), size):
            current = self._submit(rows[start:start+size], k, policy)
            if pending is not None:
                yield self._collect(pending, k)
            pending = current
        if pending is not None:
            yield self._collect(pending, k)

    def _collect(self, pending, k):
        event, result = pending
        event.synchronize()
        data = result.numpy()
        self._check(int(data[-1]))
        return data[:-1].view(np.uint32).reshape(-1, k)

    def _chunk_size(self, body):
        count = ((self.n+self.tile-1)//self.tile)*body.top_k
        return max(1, min(65535, self.max_elements//max(count, body.input_dim, body.output_dim)))

    def chunks(self, body, rows):
        k = body.top_k
        size = self._chunk_size(body)
        policy = self._policy(body, rows)
        for start in range(0, len(rows), size):
            with torch.cuda.device(self.device):
                x = torch.as_tensor(rows[start:start+size], device=self.device, dtype=torch.float64)
                ids = self._select(x.resolve_neg().contiguous(), k, policy)
            yield ids

    def _read(self, body, ids):
        with torch.cuda.device(self.device):
            output = torch.empty((len(ids), body.output_dim), dtype=torch.float64, device=self.device)
            _launch(self.lib.mn_read, torch.cuda.current_stream(self.device).cuda_stream,
                    (ids, self.weights, output), len(ids), self.n, body.top_k,
                    body.min_k if body.adaptive_k else body.top_k, body.output_dim,
                    int(body.learning_rule == "binary"))
            return output
