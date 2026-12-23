"""Same-device 0.9.3 vs 0.9.4 training and one-variable overlap measurements."""
import argparse
import ast
import base64
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
from statistics import median
import sys
import tempfile
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import torch
import mushroomnet as mn
from .device import RULES, images
from .parallel import pair, verify, train

ROOT = Path(__file__).resolve().parents[1]
DIGEST = "bb90791e9cd25b7ffa4922cfc3a6cf58e9ad3f28654600179e0635429a5168d7"


def baseline():
    bundled = ROOT/"benchmarks/legacy093.zip"
    if bundled.exists():
        raw = bundled.read_bytes()
    else:
        nb = ROOT/"results/v0.9.3/MushroomNet_v0_9_3.ipynb"
        src = "".join(json.loads(nb.read_text(encoding="utf8"))["cells"][2]["source"])
        raw = base64.b64decode(ast.literal_eval(src.split("payload = ")[1].splitlines()[0]))
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise RuntimeError("v0.9.3 source digest mismatch")
    with ZipFile(io.BytesIO(raw)) as z:
        for name in ("bindings/module.cpp", "include/mushroomnet/mushroom_body.hpp",
                     "src/mushroom_body.cpp", "src/checkpoint.cpp", "src/inference.cpp"):
            current = (ROOT/name).read_bytes().replace(b"\r\n", b"\n")
            if name == "bindings/module.cpp":
                # The new entry point is additive. Old calls use unchanged functions.
                current = current.replace(b"#include <algorithm>\n", b"", 1)
                current = (current.split(b"        // BEGIN ordered candidate batches\n")[0]
                           + current.split(b"        // END ordered candidate batches\n")[1])
            if current != z.read(name).replace(b"\r\n", b"\n"):
                raise RuntimeError("native baseline mismatch: "+name)
    return raw


def load_old(folder):
    with ZipFile(io.BytesIO(baseline())) as z:
        for name in ("__init__.py", "_cuda.py", "parallel.cu", "_tensor.py", "decision.py",
                     "trainer.py", "torch.py"):
            (folder/name).write_bytes(z.read("python/mushroomnet/"+name))
    spec = importlib.util.spec_from_file_location("mushroomnet093", folder/"__init__.py")
    old = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = old
    sys.modules[spec.name+"._core"] = mn._core
    spec.loader.exec_module(old)
    return old


def models(old, dim, kc, rule):
    kw = dict(input_dim=dim, kc_dim=kc, output_dim=10, learning_rule=rule, seed=123)
    a, b = old.MushroomBody(**kw).cuda(), mn.MushroomBody(**kw).cuda()
    if (any(m.stats()["cuda_backend"] != "fused" for m in (a,b))
            or hasattr(a._backend, "training_chunks") or not hasattr(b._backend, "training_chunks")):
        raise RuntimeError("expected the two distinct fused implementations")
    return a,b


def online(old, kc, rule, sizes, repeats):
    a,b = models(old,784,kc,rule)
    x = np.random.default_rng(42).integers(0,256,(max(sizes),784)).astype(np.float32)/255
    y = np.arange(len(x))%10
    def learn(m):
        m.clear_memory()
        return m.learn_batch(x[:n],y[:n])
    def original():
        return np.stack(list(a._candidates(x)))
    def projected():
        return np.concatenate(list(b._backend.training_chunks(b,x)))
    if rule == "count":
        row,(left,right) = pair(original, projected, repeats)
        np.testing.assert_array_equal(left,right)
        row.update(kind="projection",kc=kc,rule=rule,batch=len(x),exact=True,ids=int(left.size))
        yield row
    for n in sizes:
        row,(left,right) = pair(lambda: learn(a), lambda: learn(b), repeats)
        verify(row,left,right)
        row.update(kind="online",kc=kc,rule=rule,batch=n,same_training=a.to_bytes()==b.to_bytes())
        if not row["same_training"] or not row["exact"]:
            raise AssertionError(row)
        yield row
    if rule != "count":
        return
    # Same version and chunk boundaries. Only change submission timing.
    backend = b._backend
    def blocking(body, rows):
        step = backend._chunk_size(body)
        for start in range(0, len(rows), step):
            yield backend._collect(backend._submit(rows[start:start+step], body.top_k), body.top_k)
    pipeline = backend.training_chunks
    for limit in (8, 32):
        backend.max_elements = limit * max(784, ((kc+1023)//1024)*50)
        def run(method):
            backend.training_chunks = method
            return learn(b)
        row,(left,right) = pair(lambda:run(blocking), lambda:run(pipeline), repeats)
        verify(row,left,right)
        row.update(kind="overlap",kc=kc,rule=rule,batch=n,limit=limit,
                   same_training=a.to_bytes()==b.to_bytes())
        if not row["same_training"] or not row["exact"]:
            raise AssertionError(row)
        yield row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=Path("results/v0.9.4/training.json"))
    p.add_argument("--images",nargs="*",default=["MNIST","FashionMNIST","CIFAR10"])
    args = p.parse_args()
    if mn.__version__ != "0.9.4" or not torch.cuda.is_available():
        raise RuntimeError("requires 0.9.4 and a CUDA runtime")
    os.environ["MUSHROOMNET_CUDA_BACKEND"] = "fused"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    repeats = 6
    with tempfile.TemporaryDirectory() as folder:
        old = load_old(Path(folder))
        info = dict(version=mn.__version__, baseline="0.9.3", digest=DIGEST, repeats=repeats,
                    gpu=torch.cuda.get_device_name(),torch=torch.__version__,cuda=torch.version.cuda,
                    first_ms=[],rows=[])
        for pkg in (old, mn):
            start = perf_counter()
            pkg.MushroomBody().cuda()
            torch.cuda.synchronize()
            info["first_ms"].append((perf_counter()-start)*1000)
        print(info,flush=True)
        def save(group):
            rows = list(group)
            info["rows"].extend(rows)
            args.output.write_text(json.dumps(info,allow_nan=False,indent=2),encoding="utf8")
            print(len(info["rows"]),rows[0].get("dataset",rows[0]["kc"]),rows[0]["rule"],
                  round(median(r["speedup"] for r in rows),3),flush=True)
        for kc in (5000,10000,100000,1000000):
            for rule in RULES:
                save(online(old,kc,rule,(64,256,1024),repeats))
        x = np.random.default_rng(10).integers(0,8,(256,28,28)).astype(np.float32)/7
        y = np.arange(len(x))%10
        save(train(old,"synthetic",(x[:192],y[:192],x[192:],y[192:]),repeats,models))
        for name in args.images:
            print("loading",name,flush=True)
            save(train(old,name,images(name,Path("build/torchvision")),repeats,models))


if __name__ == "__main__":
    main()
