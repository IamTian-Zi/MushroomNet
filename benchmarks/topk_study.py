"""Opt-in Top-K filter experiment. Does not replace any installed package files."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np

HERE = Path(__file__).resolve().parent
SOURCE = "6dfa008888953a5c4db9252f286784978d456505d8e508ef479746163aeb0fb6"
HOOK = """
    if constexpr (project) {
        __shared__ pruning::Work work;
        const auto offset = (row * gridDim.x + blockIdx.x)*k;
        if (pruning::top(work, keys, start, min(tile, width-start), k,
                         out+offset, winners+offset)) return;
    }
"""


def source():
    raw = (HERE.parent/"python/mushroomnet/parallel.cu").read_bytes()
    if hashlib.sha256(raw).hexdigest()!=SOURCE:
        # Continue to reproduce the original study after the kernel evolves.
        from .dispatch import archive094
        from zipfile import ZipFile
        import io
        with ZipFile(io.BytesIO(archive094())) as z:
            raw = z.read("python/mushroomnet/parallel.cu")
    if hashlib.sha256(raw).hexdigest()!=SOURCE:
        raise ValueError("expected archived v0.9.4 kernel")
    code = raw.decode()
    header = (HERE/"topk_filter.cuh").read_text(encoding="utf8")
    return (code.replace("namespace {",header+"\nnamespace {",1)
            .replace("    int begin_bit = 0;",HOOK+"    int begin_bit = 0;",1))


def prototype(folder):
    import torch
    from mushroomnet import _cuda
    path = folder/"_probe.py"
    path.write_bytes(Path(_cuda.__file__).read_bytes())
    (folder/"parallel.cu").write_text(source(),encoding="utf8")
    spec = importlib.util.spec_from_file_location("mushroomnet._probe",path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    lib, error = mod._library(torch.cuda.get_device_capability())
    if error:
        raise RuntimeError(error)
    return lib


def models(lib, n, rule="count", k=50, d=784, fan=10):
    import mushroomnet as mn
    a,b = [mn.MushroomBody(d,n,fan,k,10,learning_rule=rule,seed=123).cuda() for _ in range(2)]
    assert a.stats()["cuda_backend"] == b.stats()["cuda_backend"] == "fused"
    assert a._backend.lib is not lib
    b._backend.lib = lib
    return a,b


def candidates(model, x):
    return np.concatenate(list(model._backend.training_chunks(model,x)))


def boundaries(lib):
    import torch
    rng = np.random.default_rng(105)
    x = rng.standard_normal((12,32))
    x[0] = 0
    x[1] = -1
    x[2] = np.arange(32)%2
    x[3] = 1 + np.arange(32)*np.finfo(float).eps
    x[4] *= 1e-315
    x[5] *= 1e307
    x[6] = -0.
    checks = 0
    for n in (127,128,129,1023,1024,1025,2176,25003):
        for k in (1,31,50,64,65,128):
            if k>n:
                continue
            a,b = models(lib,n,k=k,d=32,fan=1)
            ref = candidates(a,x)
            np.testing.assert_array_equal(ref,candidates(b,x))
            other = torch.cat(list(b._backend.chunks(b,x))).cpu().numpy()
            np.testing.assert_array_equal(ref,other)
            checks += 1
    return checks


def run(dest):
    import torch
    import mushroomnet as mn
    from .parallel import pair
    if mn.__version__!="0.9.4" or not torch.cuda.is_available():
        raise RuntimeError("requires the v0.9.4 package and CUDA")
    os.environ["MUSHROOMNET_CUDA_BACKEND"]="fused"
    dest.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory() as folder:
        lib = prototype(Path(folder))
        result = dict(gpu=torch.cuda.get_device_name(),torch=torch.__version__,baseline=mn.__version__,
                      source_sha=SOURCE,prototype_sha=hashlib.sha256(source().encode()).hexdigest(),
                      boundary_pairs=boundaries(lib),rows=[])
        print(result,flush=True)
        def measure(kind, name, n, x, a, b, fn):
            metrics,(left,right) = pair(lambda:fn(a),lambda:fn(b),6)
            np.testing.assert_array_equal(left,right)
            metrics.update(task=kind,distribution=name,kc=n,batch=len(x),rule=a.learning_rule,
                           exact=True,values=int(left.size))
            if kind=="learn":
                metrics["snapshot"] = a.to_bytes()==b.to_bytes()
                assert metrics["snapshot"]
            print(kind,name,n,len(x),a.learning_rule,round(metrics["speedup"],3),flush=True)
            result["rows"].append(metrics)
            dest.write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf8")

        rng = np.random.default_rng(42)
        images = rng.integers(0,256,(1024,784)).astype(np.float32)/255
        for n in (5000,100000,1000000):
            a,b = models(lib,n)
            for size in (1,64,256,1024):
                x = images[:size]
                measure("select","image",n,x,a,b,lambda m:candidates(m,x))
            if n == 1000000:
                for name,x in (("signed",rng.standard_normal((128,784))),
                               ("binary",rng.integers(0,2,(128,784)).astype(float)),
                               ("sparse",(rng.random((128,784))<.01).astype(float)),
                               ("zero",np.zeros((128,784)))):
                    measure("select",name,n,x,a,b,lambda m:candidates(m,x))
            del a,b
        for rule in ("binary","count","decay"):
            n = 1000000
            a,b = models(lib,n,rule)
            for size in (64,1024):
                x = images[:size]
                y = np.arange(size)%10
                def learn(m):
                    m.clear_memory()
                    return m.learn_batch(x,y)
                measure("learn","image",n,x,a,b,learn)
                measure("predict","image",n,x,a,b,lambda m:m.predict_batch(x))
            del a,b


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=Path("results/topk_study/timing.json"))
    run(parser.parse_args().output)
