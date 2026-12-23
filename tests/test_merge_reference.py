"""Check the tiled ordering invariant independently of CUDA availability."""

import numpy as np
import pytest

import mushroomnet as mn


def tiled(scores, k):
    ids = np.arange(len(scores))
    width = 1024
    while True:
        blocks = []
        for pos in range(0, len(ids), width):
            part = ids[pos:pos+width]
            order = np.argsort(-scores[part], kind="stable")
            blocks.append(part[order[:k]])
        ids = np.concatenate(blocks)
        if len(blocks) == 1:
            return ids
        width = 1024//k*k


@pytest.mark.parametrize("k", [1, 3, 31, 50, 64, 127, 128])
def test_merge_reference(k):
    n = 1024*23+3
    rng = np.random.default_rng(923)
    model = mn.MushroomBody(32,n,7,k,adaptive_k=False)
    wires = model.wiring
    for x in [np.zeros(32), -np.ones(32), rng.integers(-1,2,32).astype(float),
              rng.standard_normal(32)]:
        sums = np.zeros(n)
        for indices in wires.T:
            sums += x[indices]
        np.testing.assert_array_equal(tiled(sums,k), model.encode(x))
