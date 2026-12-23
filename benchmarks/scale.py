"""Supplementary ordered online training sweep. Run as python -m benchmarks.scale."""
import json
from pathlib import Path

import numpy as np

from .device import body, timed, verify, RULES


def main():
    x = np.random.default_rng(42).integers(0, 256, (64, 784)).astype(np.float32)/255
    y = np.arange(64) % 10
    rows = []
    for n in (5000, 10000, 100000, 1000000):
        for rule in RULES:
            a, b = body(n, rule), body(n, rule).cuda()

            def train(m):
                m.clear_memory()
                return m.learn_batch(x, y)

            cpu, ref = timed(lambda: train(a), False)
            gpu, out = timed(lambda: train(b), True)
            row = dict(kc=n, rule=rule, batch=64, cpu_ms=cpu, cuda_ms=gpu, speedup=cpu/gpu,
                       same_training=a.to_bytes() == b.to_bytes())
            verify(row, ref, out)
            if not (row["same_training"] and row["scores_ok"] and row["label_changes"] == 0):
                raise RuntimeError(row)
            rows.append(row)
            print(n, rule, round(cpu, 3), round(gpu, 3), round(cpu/gpu, 2), flush=True)
            del a, b
    path = Path("results/v0.9.2/scale.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
