"""v0.9.2 paired native/CUDA benchmark. No CPU fallback for requested CUDA."""

import argparse
import gc
import json
import os
from pathlib import Path
import platform
import statistics
from time import perf_counter

import numpy as np
import torch
from torch.utils.data import TensorDataset

import mushroomnet as mn
from .batch import peak_bytes

RULES = ("binary", "count", "decay")


def body(kc, rule, dim=784):
    return mn.MushroomBody(dim, kc, output_dim=10, learning_rule=rule, seed=123)


def timed(action, cuda, repeats=3):
    def run():
        if cuda:
            torch.cuda.synchronize()
        start = perf_counter()
        value = action()
        if cuda:
            torch.cuda.synchronize()
        return (perf_counter()-start)*1000, value
    run()
    times = []
    for _ in range(repeats):
        duration, result = run()
        times.append(duration)
    return statistics.median(times), result


def verify(row, a, b):
    row["max_abs"] = float(np.abs(a-b).max())
    row["label_changes"] = int((a.argmax(1) != b.argmax(1)).sum())
    row["scores_ok"] = bool(np.allclose(a, b, rtol=1e-12, atol=1e-14))


def sweep(kc, rule, sizes, cuda):
    rng = np.random.default_rng(42)
    x = rng.integers(0, 256, size=(max(sizes), 784)).astype(np.float32)/255
    y = np.arange(len(x)) % 10
    native = body(kc, rule)
    # Include learned and unseen examples in the same query batch.
    native.fit(x[:32], y[:32])
    stats = native.stats()
    if cuda:
        gpu = mn.MushroomBody.from_bytes(native.to_bytes()).cuda()
        mirror = gpu.stats()["device_bytes"]
    for size in sizes:
        batch = x[:size]
        ms, ref = timed(lambda: native.predict_batch(batch), False)
        row = dict(kc=kc, rule=rule, batch=size, cpu_ms=ms, model_bytes=stats["storage_bytes"])
        if cuda:
            torch.cuda.reset_peak_memory_stats()
            elapsed, out = timed(lambda: gpu.predict_batch(batch), True)
            row.update(cuda_ms=elapsed, speedup=ms/elapsed, device_bytes=mirror,
                       cuda_peak_bytes=torch.cuda.max_memory_allocated())
            verify(row, ref, out)
        row["process_peak_bytes"] = peak_bytes()
        yield row


def training(name, x, y, test, truth, cuda):
    ds = TensorDataset(torch.as_tensor(x), torch.as_tensor(y))
    for rule in RULES:
        for mode in mn.Trainer.STRATEGIES:
            row = dict(dataset=name, rule=rule, mode=mode, train=len(x), test=len(test))
            for device in (["cpu", "cuda"] if cuda else ["cpu"]):
                memory = body(5000, rule, x[0].size).to(device)
                def fit():
                    memory.clear_memory()
                    trainer = mn.Trainer(memory, strategy=mode, seed=123)
                    return trainer.fit(ds, batch_size=64).history[-1]
                if device == "cuda":
                    torch.cuda.reset_peak_memory_stats()
                ms, stats = timed(fit, device == "cuda")
                row[device+"_train_ms"] = ms
                pred_ms, scores = timed(lambda: memory.predict_images(test), device == "cuda")
                row[device+"_infer_ms"] = pred_ms
                row[device+"_accuracy"] = float((scores.argmax(1) == truth).mean())
                if device == "cpu":
                    native, ref, baseline = memory, scores, stats
                    row["writes"] = stats.observed + stats.replayed
                else:
                    row["cuda_peak_bytes"] = torch.cuda.max_memory_allocated()
                    row["same_training"] = baseline == stats and native.to_bytes() == memory.to_bytes()
                    verify(row, ref, scores)
                    row["round_trip"] = memory.cpu().to_bytes() == native.to_bytes()
            row["process_peak_bytes"] = peak_bytes()
            yield row


def images(name, root):
    from torchvision import datasets
    cls = getattr(datasets, name)
    def sample(train, size):
        ds = cls(root=str(root), train=train, download=True)
        ids = np.random.default_rng(123 if train else 456).choice(len(ds), size, replace=False)
        return np.asarray(ds.data)[ids].astype(np.float32)/255, np.asarray(ds.targets)[ids]
    return *sample(True, 512), *sample(False, 256)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--native-only", action="store_true")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--images", action="store_true")
    p.add_argument("--output", type=Path, default=Path("results/v0.9.2/device.json"))
    args = p.parse_args()
    cuda = not args.native_only
    if cuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA required for comparisons. Select a GPU runtime.")
    sizes = (1, 64) if args.quick else (1, 16, 64, 256, 1024)
    dims = (5000,) if args.quick else (5000, 10000, 100000, 1000000)
    result = dict(version=mn.__version__, torch=torch.__version__, numpy=np.__version__,
                  gpu=torch.cuda.get_device_name() if cuda else None, cuda=torch.version.cuda,
                  cpu=platform.processor(), threads=os.cpu_count(), platform=platform.platform(),
                  simd=mn.MushroomBody.simd_available(), inference=[], training=[], errors=[])
    args.output.parent.mkdir(exist_ok=True, parents=True)

    def save():
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")

    print("MushroomNet", mn.__version__, "GPU", result["gpu"], flush=True)
    rng = np.random.default_rng(10)
    x = rng.integers(0, 8, (256, 28, 28)).astype(np.float32)/7
    y = np.arange(len(x)) % 10
    result["training"].extend(training("synthetic", x[:192], y[:192], x[192:], y[192:], cuda))
    save()
    for kc in dims:
        for rule in RULES:
            gc.collect()
            result["inference"].extend(sweep(kc, rule, sizes, cuda))
            last = result["inference"][-1]
            print(kc, rule, "batch", last["batch"], "ms", round(last["cpu_ms"], 3),
                  "CUDA", last.get("cuda_ms"), flush=True)
            save()
    if args.images:
        for name in ("MNIST", "FashionMNIST", "CIFAR10"):
            try:
                data = images(name, Path("build/torchvision"))
            except Exception as exc:
                result["errors"].append([name, str(exc)])
                save()
                continue
            result["training"].extend(training(name, *data, cuda))
            save()
            print(name, "complete", flush=True)
    failures = [row for key in ("inference", "training") for row in result[key]
                if not row.get("scores_ok", True) or row.get("label_changes", 0)
                or not row.get("same_training", True) or not row.get("round_trip", True)]
    print("inference", len(result["inference"]), "training", len(result["training"]),
          "mismatches", len(failures), "dataset errors", result["errors"])
    if failures or result["errors"]:
        raise RuntimeError("Incomplete or inconsistent results. Inspect the JSON file.")


if __name__ == "__main__":
    main()
