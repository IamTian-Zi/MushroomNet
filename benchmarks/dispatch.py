"""On-device comparison of the archived 0.9.4 and adaptive 0.9.5 kernels."""
import argparse
import ast
import base64
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DIGEST = "83836afb866e55e3fde3a728cfdc484c0f5e8342b47b429a6c15d0b335425486"
SIZES = (1,16,64,256,1024)
SOURCES = ("gray","signed","binary","sparse","zero","four","mixed","MNIST","FashionMNIST")
REPEATS = 6


def archive094():
    bundled = ROOT/"benchmarks/legacy094.zip"
    if bundled.exists():
        raw = bundled.read_bytes()
    else:
        file = ROOT/"results/v0.9.4/MushroomNet_v0_9_4.ipynb"
        src = "".join(json.loads(file.read_text(encoding="utf8"))["cells"][2]["source"])
        raw = base64.b64decode(ast.literal_eval(src.split("payload = ")[1].splitlines()[0]))
    if hashlib.sha256(raw).hexdigest()!=DIGEST:
        raise RuntimeError("v0.9.4 archive digest mismatch")
    return raw


def load_old(folder):
    import mushroomnet as mn
    with ZipFile(io.BytesIO(archive094())) as z:
        for name in ("bindings/module.cpp","include/mushroomnet/mushroom_body.hpp",
                     "src/mushroom_body.cpp","src/checkpoint.cpp","src/inference.cpp"):
            if (ROOT/name).read_bytes().replace(b"\r\n",b"\n")!=z.read(name).replace(b"\r\n",b"\n"):
                raise RuntimeError("native core differs: "+name)
        for name in ("__init__.py","_cuda.py","parallel.cu","_tensor.py","decision.py",
                     "trainer.py","torch.py"):
            (folder/name).write_bytes(z.read("python/mushroomnet/"+name))
    spec = importlib.util.spec_from_file_location("mushroomnet094", folder/"__init__.py")
    pkg = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = pkg
    sys.modules[spec.name+"._core"] = mn._core
    spec.loader.exec_module(pkg)
    return pkg


def inputs():
    rng = np.random.default_rng(42)
    shape = (max(SIZES),784)
    y = np.arange(shape[0])%10
    gray = rng.integers(0,256,shape).astype(np.float32)/255
    binary = rng.integers(0,2,shape).astype(np.float32)
    mixed = gray.copy()
    mixed[1::2] = binary[1::2]
    yield "gray",gray,y
    yield "signed",rng.standard_normal(shape).astype(np.float32),y
    yield "binary",binary,y
    yield "sparse",(rng.random(shape)<.01).astype(np.float32),y
    yield "zero",np.zeros(shape,dtype=np.float32),y
    yield "four",rng.integers(0,4,shape).astype(np.float32),y
    yield "mixed",mixed,y
    from torchvision import datasets
    for name in SOURCES[-2:]:
        ds = getattr(datasets,name)(root="build/vision",train=True,download=True)
        index = np.random.default_rng(123).choice(len(ds),size=shape[0],replace=False)
        yield name,np.asarray(ds.data)[index].reshape(shape).astype(np.float32)/255,np.asarray(ds.targets)[index]


def sweep(old, name, x, y, n, rule):
    import mushroomnet as mn
    from .parallel import pair
    config = dict(input_dim=784,kc_dim=n,output_dim=10,learning_rule=rule,seed=123)
    a,b = old.MushroomBody(**config).cuda(),mn.MushroomBody(**config).cuda()
    assert a.stats()["cuda_backend"]==b.stats()["cuda_backend"]=="fused"
    assert a._backend.lib is not b._backend.lib and not hasattr(a,"topk_algorithm")
    assert b.topk_algorithm=="auto"
    def ids(model, data):
        return np.concatenate(list(model._backend.training_chunks(model,data)))
    def measure(task, left, right, mode):
        metrics,(u,v) = pair(left,right,REPEATS)
        np.testing.assert_array_equal(u,v)
        metrics.update(task=task,source=name,kc=n,rule=rule,batch=len(data),route=b.last_topk_algorithm,
                       policy=mode,exact=True,values=int(u.size))
        if task=="learn":
            metrics["snapshot"] = a.to_bytes()==b.to_bytes()
            if not metrics["snapshot"]:
                raise AssertionError(metrics)
        return metrics

    # Pre-train identically. Inference is measured after mirror refresh.
    a.fit(x[:64],y[:64])
    b.fit(x[:64],y[:64])
    if a.to_bytes()!=b.to_bytes():
        raise AssertionError("initial memories differ")
    sizes = SIZES if rule=="count" else (64,256)
    for size in sizes:
        data,labels = x[:size],y[:size]
        if n==1000000 and size!=sizes[0]:
            for model in (a,b):
                model.clear_memory()
                model.fit(x[:64],y[:64])
        expected = ids(a,data)
        actual = ids(b,data)
        np.testing.assert_array_equal(actual,expected)
        route = b.last_topk_algorithm
        row = measure("predict",lambda:a.predict_batch(data),lambda:b.predict_batch(data),"auto")
        assert row["route"]==route
        row["candidate_ids"] = int(actual.size)
        yield row
        if n==1000000 and size==256 and rule=="count":
            for policy in ("radix","filter"):
                b.topk_algorithm = policy
                np.testing.assert_array_equal(ids(b,data),expected)
                check = measure("manual",lambda:a.predict_batch(data),lambda:b.predict_batch(data),policy)
                check["candidate_ids"] = int(expected.size)
                yield check
            b.topk_algorithm = "auto"
        if n==1000000:
            def learn(m):
                m.clear_memory()
                return m.learn_batch(data,labels)
            row = measure("learn",lambda:learn(a),lambda:learn(b),"auto")
            assert row["route"]==route
            yield row


def main():
    import mushroomnet as mn
    import torch
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=Path("results/v0.9.5/dispatch.json"))
    dest = p.parse_args().output
    if mn.__version__!="0.9.5" or not torch.cuda.is_available():
        raise RuntimeError("requires v0.9.5 and CUDA")
    os.environ["MUSHROOMNET_CUDA_BACKEND"]="fused"
    dest.parent.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory() as folder:
        old = load_old(Path(folder))
        result = dict(baseline="0.9.4",version=mn.__version__,baseline_sha256=DIGEST,
                      gpu=torch.cuda.get_device_name(),torch=torch.__version__,cuda=torch.version.cuda,
                      repeats=REPEATS,inputs={},rows=[])
        print(result,flush=True)
        for name,x,y in inputs():
            print("begin",name,flush=True)
            result["inputs"][name] = hashlib.sha256(x.tobytes()+y.astype("<i8").tobytes()).hexdigest()
            configs = [(n,"count") for n in (5000,100000,1000000)]
            if name in ("MNIST","FashionMNIST"):
                configs += [(1000000,r) for r in ("binary","decay")]
            for n,rule in configs:
                rows = list(sweep(old,name,x,y,n,rule))
                result["rows"].extend(rows)
                dest.write_text(json.dumps(result,allow_nan=False,indent=2),encoding="utf8")
                print("pairs",len(result["rows"]),name,n,rule,
                      "predict",[(r["route"],round(r["speedup"],2)) for r in rows
                                 if r["task"]=="predict"],flush=True)


if __name__=="__main__":
    main()
