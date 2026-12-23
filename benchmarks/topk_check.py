"""Recalculate the paired timings and estimate the filter branch mix on CPU."""
import hashlib
import json
from itertools import product
from math import isfinite
from pathlib import Path
from statistics import median

import numpy as np

from .topk_study import SOURCE, source


def checked(path):
    data = json.loads(path.read_text(encoding="utf8"))
    if (data["boundary_pairs"]!=47 or data["baseline"]!="0.9.4" or data["source_sha"]!=SOURCE
            or data["prototype_sha"]!=hashlib.sha256(source().encode()).hexdigest()):
        raise ValueError("unexpected kernel or incomplete boundary checks")
    expected = set(product(["select"],[5000,100000,1000000],[1,64,256,1024],["count"],["image"]))
    expected.update(product(["select"],[1000000],[128],["count"],["signed","binary","zero","sparse"]))
    expected.update(product(["learn","predict"],[1000000],[64,1024],["binary","count","decay"],["image"]))
    for r in data["rows"]:
        key = tuple(r[f] for f in ("task","kc","batch","rule","distribution"))
        if key not in expected:
            raise ValueError(f"unexpected trial {key}")
        expected.remove(key)
        times = r["trials_ms"]
        if len(times)!=2 or any(len(t)!=6 or any(not isfinite(x) or x<=0 for x in t) for t in times):
            raise ValueError(f"invalid measurements {key}")
        a,b = map(median,times)
        if (a!=r["old_ms"] or b!=r["new_ms"] or a/b!=r["speedup"] or not r["exact"]
                or r["values"]!=r["batch"]*(50 if r["task"]=="select" else 10)
                or (r["task"]=="learn" and not r["snapshot"])):
            raise ValueError(f"timing or parity failure {key}")
    if expected:
        raise ValueError(f"incomplete trial set {expected}")
    return data["rows"]


def distribution():
    import mushroomnet as mn
    # Diagnostic only, no GPU timings. Sample 64 full tiles on each of 32 rows.
    rng = np.random.default_rng(42)
    x = rng.integers(0,256,(1024,784)).astype(np.float32)/255
    inputs = dict(image=x, signed=rng.standard_normal((128,784)),
                  binary=rng.integers(0,2,(128,784)).astype(float),
                  sparse=(rng.random((128,784))<.01).astype(float), zero=np.zeros((128,784)))
    wiring = mn.MushroomBody(784,1000000,seed=123).wiring
    table = wiring[:976*1024].reshape(976,1024,10)[np.linspace(0,975,64,dtype=int)]
    counts = {}
    for name, features in inputs.items():
        uniform = fallback = 0
        for row in features[:32].astype(float):
            scores = np.zeros((64,1024))
            for f in range(10):
                scores += row[table[:,:,f]]
            lo = scores.min(axis=1,keepdims=True)
            span = scores.max(axis=1,keepdims=True)-lo
            live = span[:,0]>0
            uniform += int((~live).sum())
            if live.any():
                bucket = np.floor((scores[live]-lo[live])*(127./span[live])).clip(0,127)
                cut = np.partition(bucket,-50,axis=1)[:, -50, None]
                fallback += int(((bucket>=cut).sum(axis=1)>128).sum())
        counts[name] = dict(uniform=uniform,full_sort=fallback,small_sort=2048-uniform-fallback)
    return counts


if __name__=="__main__":
    folder = Path("results/topk_study")
    rows = checked(folder/"timing.json")
    for task in ("select","learn","predict"):
        part = [r for r in rows if r["task"]==task]
        print(task,len(part),sum(r["values"] for r in part),median(r["speedup"] for r in part))
    mix = distribution()
    (folder/"cpu_filter_counts.json").write_text(json.dumps(mix,indent=2),encoding="utf8")
    print(mix)
