"""Hold the CUDA kernels fixed and vary the number of images per launch."""
import json
import math
import os
from pathlib import Path
import statistics
from time import perf_counter

import numpy as np
import torch
import mushroomnet as mn


def measure():
    os.environ["MUSHROOMNET_CUDA_BACKEND"] = "fused"
    x = np.random.default_rng(42).integers(0, 256, (256, 784)).astype(np.float32)/255
    results = []
    for n in (5000, 10000, 100000, 1000000):
        m = mn.MushroomBody(784, n, output_dim=10, learning_rule="count").cuda()
        m.fit(x[:32], np.arange(32)%10)
        backend = m._backend
        assert m.stats()["cuda_backend"] == "fused"
        unit = max(math.ceil(n/1024)*50, 784)
        limits = [unit, 4*unit, backend.max_elements]
        times = [[], [], []]
        ref = None
        for order in ((0, 1, 2), (0, 1, 2), (1, 2, 0), (2, 0, 1)):
            for index in order:
                backend.max_elements = limits[index]
                torch.cuda.synchronize()
                start = perf_counter()
                scores = m.predict_batch(x)
                torch.cuda.synchronize()
                times[index].append((perf_counter()-start)*1000)
                if ref is None:
                    ref = scores
                np.testing.assert_array_equal(scores, ref)
        trials = [t[1:] for t in times]
        results.append(dict(kc=n, batch=len(x), rows_per_chunk=[min(len(x),v//unit) for v in limits],
                            trials_ms=trials, median_ms=list(map(statistics.median,trials)), exact=True))
    return results


if __name__ == "__main__":
    if mn.__version__ != "0.9.3":
        raise RuntimeError("Use the archived 0.9.3 notebook or run benchmarks.training for 0.9.4")
    path = Path("results/v0.9.3/concurrency.json")
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(measure(), indent=2), encoding="utf8")
