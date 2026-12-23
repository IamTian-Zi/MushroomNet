"""Compare v0.9.2 and v0.9.3 in one CUDA process with the identical native core."""
import argparse
from dataclasses import asdict
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import statistics
import sys
import tempfile
from time import perf_counter
from zipfile import ZipFile
import ast
import base64

import numpy as np
import torch
from torch.utils.data import TensorDataset
import mushroomnet as mn
from .device import RULES, images


def legacy_files():
    """Read only release sources, never execute any notebook cells."""
    root = Path(__file__).resolve().parents[1]
    bundled = root/"benchmarks/legacy092.zip"
    if bundled.exists():
        archive = bundled.read_bytes()
    else:
        notebook = root/"results/v0.9.2/MushroomNet_v0_9_2.ipynb"
        source = "".join(json.loads(notebook.read_text(encoding="utf8"))["cells"][2]["source"])
        archive = base64.b64decode(ast.literal_eval(source.split("payload = ")[1].splitlines()[0]))
    with ZipFile(io.BytesIO(archive)) as z:
        for name in ("bindings/module.cpp", "include/mushroomnet/mushroom_body.hpp",
                     "src/mushroom_body.cpp", "src/checkpoint.cpp", "src/inference.cpp"):
            if (root/name).read_bytes().replace(b"\r\n", b"\n") != z.read(name).replace(b"\r\n", b"\n"):
                raise RuntimeError(f"native implementation drifted: {name}")
        files = {name: z.read("python/mushroomnet/"+name)
                 for name in ("__init__.py", "trainer.py", "decision.py", "_tensor.py", "torch.py")}
    digest = hashlib.sha256(files["_tensor.py"]).hexdigest()
    if digest != "273ebdbb2d7af73fc9e962e5b6bb6364a1156264a176d31e6862a4cf4891aec3":
        raise RuntimeError("unexpected v0.9.2 CUDA baseline")
    return archive, files


def load_legacy(folder):
    _, sources = legacy_files()
    for name, raw in sources.items():
        (folder/name).write_bytes(raw)
    spec = importlib.util.spec_from_file_location("mushroomnet092", folder/"__init__.py")
    old = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = old
    sys.modules[spec.name+"._core"] = mn._core
    spec.loader.exec_module(old)
    return old


def pair(old, new, repeats):
    # Warm both paths. Measure completed operations, including host transfers.
    funcs = (old, new)
    times = [[], []]
    peaks = [0, 0]
    output = [None, None]
    for fn in funcs:
        fn()
    for i in range(repeats):
        for j in ((0,1) if i % 2 == 0 else (1,0)):
            torch.cuda.synchronize()
            start_mem = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            start = perf_counter()
            output[j] = funcs[j]()
            torch.cuda.synchronize()
            times[j].append((perf_counter()-start)*1000)
            peaks[j] = max(peaks[j], torch.cuda.max_memory_allocated()-start_mem)
    a,b = map(statistics.median,times)
    return dict(old_ms=a, new_ms=b, speedup=a/b, trials_ms=times, scratch_bytes=peaks), output


def verify(row, a, b):
    row.update(max_abs=float(np.abs(a-b).max()), labels_changed=int((a.argmax(1)!=b.argmax(1)).sum()),
               rows=len(a), exact=bool(np.array_equal(a,b)))
    if row["labels_changed"] or not np.allclose(a, b, rtol=1e-12, atol=1e-14):
        raise AssertionError(row)


def models(legacy, dim, kc, rule):
    args = dict(input_dim=dim, kc_dim=kc, output_dim=10, learning_rule=rule, seed=123)
    a = legacy.MushroomBody(**args).cuda()
    b = mn.MushroomBody(**args).cuda()
    if type(a._backend).__name__ != "TensorBackend" or type(b._backend).__name__ != "ParallelBackend":
        raise RuntimeError("benchmark requires both original and fused kernels")
    return a,b


def sweep(legacy, kc, rule, sizes, repeats):
    a,b = models(legacy,784,kc,rule)
    x = np.random.default_rng(42).integers(0,256,(1024,784)).astype(np.float32)/255
    y = np.arange(64)%10
    def learn(m):
        m.clear_memory()
        return m.learn_batch(x[:64],y)
    row, (left,right) = pair(lambda:learn(a),lambda:learn(b),repeats)
    verify(row,left,right)
    row.update(kc=kc,rule=rule,batch=64,kind="online",same_training=a.to_bytes()==b.to_bytes())
    if not row["same_training"]:
        raise AssertionError(row)
    yield row
    for model in (a,b):
        model.clear_memory()
        model.fit(x[:32], y[:32])
    if a.to_bytes()!=b.to_bytes():
        raise AssertionError("inference models differ")
    # Compare the full ordered candidate list for every query before adaptive K.
    def candidates(model):
        return np.stack(list(model._candidates(x[:max(sizes)])))
    np.testing.assert_array_equal(candidates(a), candidates(b))
    for size in sizes:
        query = x[:size]
        row, (left,right) = pair(lambda:a.predict_batch(query), lambda:b.predict_batch(query), repeats)
        verify(row,left,right)
        row.update(kind="predict",kc=kc,rule=rule,batch=size,
                   old_resident=a._backend.storage_bytes,new_resident=b._backend.storage_bytes)
        yield row


def train(legacy, name, data, repeats, make_models=models):
    x,y,test,truth = data
    ds = TensorDataset(torch.from_numpy(x),torch.from_numpy(y))
    for rule in RULES:
        a,b = make_models(legacy,x[0].size,5000,rule)
        for mode in mn.Trainer.STRATEGIES:
            def fit(pkg,m):
                m.clear_memory()
                return pkg.Trainer(m,strategy=mode,seed=123).fit(ds,batch_size=64).history[-1]
            row, (l,r) = pair(lambda: fit(legacy,a),lambda:fit(mn,b),repeats)
            row.update(kind="trainer",dataset=name,kc=5000,rule=rule,mode=mode,
                       writes=l.observed+l.replayed,same_training=a.to_bytes()==b.to_bytes(),
                       same_history=asdict(l)==asdict(r))
            if not row["same_training"] or not row["same_history"]:
                raise AssertionError(row)
            left,right = a.predict_images(test),b.predict_images(test)
            verify(row,left,right)
            row.update(accuracy=float((left.argmax(1)==truth).mean()))
            yield row


def main():
    if mn.__version__ != "0.9.3":
        raise RuntimeError("Use the archived 0.9.3 notebook or run benchmarks.training for 0.9.4")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--images", nargs="*", default=[])
    parser.add_argument("--output",type=Path,default=Path("results/v0.9.3/parallel.json"))
    args=parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    os.environ["MUSHROOMNET_CUDA_BACKEND"]="fused"
    args.output.parent.mkdir(exist_ok=True,parents=True)
    repeats=2 if args.quick else 4
    sizes=(1,64) if args.quick else (1,16,64,256,1024)
    dims=(5000,) if args.quick else (5000,10000,100000,1000000)
    with tempfile.TemporaryDirectory() as folder:
        legacy=load_legacy(Path(folder))
        start=perf_counter()
        probe=mn.MushroomBody().cuda()
        torch.cuda.synchronize()
        first=(perf_counter()-start)*1000
        del probe
        result=dict(baseline="0.9.2",version=mn.__version__,torch=torch.__version__,cuda=torch.version.cuda,
                    gpu=torch.cuda.get_device_name(),first_cuda_ms=first,repeats=repeats,rows=[])
        print(result,flush=True)
        def save(rows):
            result["rows"].extend(rows)
            args.output.write_text(json.dumps(result,allow_nan=False,indent=2),encoding="utf8")
            print("pairs",len(result["rows"]),"median",round(statistics.median(r["speedup"] for r in rows),2),
                  "last",rows[-1].get("dataset",rows[-1]["kc"]),rows[-1]["rule"],flush=True)
        for n in dims:
            for rule in RULES:
                save(list(sweep(legacy,n,rule,sizes,repeats)))
        x=np.random.default_rng(10).integers(0,8,(256,28,28)).astype(np.float32)/7
        y=np.arange(len(x))%10
        save(list(train(legacy,"synthetic",(x[:192],y[:192],x[192:],y[192:]),repeats)))
        for name in args.images:
            print("loading",name,flush=True)
            save(list(train(legacy,name,images(name,Path("build/torchvision")),repeats)))


if __name__ == "__main__":
    main()
