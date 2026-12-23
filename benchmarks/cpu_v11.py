"""Compare two installed wheels, a PyTorch MLP and dense KC projection on CPU.

Run python benchmarks/cpu_v11.py OLD_TARGET NEW_TARGET OUTPUT.json
with two pip --target directories. Requires NumPy, scikit-learn and torch.
"""
from contextlib import nullcontext
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
from time import perf_counter_ns as clock

import numpy as np


def batch_times(fn, x):
    """Median microseconds per row. Allocate a fresh output on each call."""
    result = {}
    for size in (1, 32, 256):
        rows = x[:size]
        for _ in range(5):
            fn(rows)
        times = []
        for _ in range(31):
            start = clock()
            out = fn(rows)
            times.append(clock() - start)
        result[str(size)] = float(np.median(times)) / (size * 1000)
    return result


def dense_control(model, test, scores, ids):
    wiring = model.wiring
    dense = np.zeros((5000, 64), dtype=np.float32)
    np.add.at(dense, (np.arange(5000)[:, None], wiring), 1)
    # Digits has multiples of 1/16, so all ten-term sums are exact in float32.
    sums = test @ dense.T
    direct = np.zeros_like(sums)
    for column in wiring.T:
        direct += test[:, column]
    np.testing.assert_array_equal(direct, sums)
    top = np.argsort(-sums, axis=1, kind="stable")[:, :50]
    weights = model.weights
    for row, active, expected in zip(top, ids, scores):
        hits = (weights[:, row] == 0).sum(axis=1).max()
        k = 50 - (int(hits) + 1) // 2
        np.testing.assert_array_equal(row[:k], active)
        np.testing.assert_array_equal(1 - weights[:, row[:k]].mean(axis=1), expected)
    return dict(projection_only=batch_times(lambda rows: rows @ dense.T, test),
                matrix_bytes=dense.nbytes, kc_sums_checked=sums.size)


def verify(model, test, truth, seed, folder, kind):
    # Check ordered IDs, all channel scores, reference and threaded batches.
    ids = [model.encode(row) for row in test]
    scores = np.stack([model.predict(row) for row in test])
    for threads, simd in [(1, False), (1, True), (3, True)]:
        np.testing.assert_array_equal(
            model.predict_batch(test, threads=threads, simd=simd), scores)
    saved = model.to_bytes()
    extra = {}
    if kind == "new":
        extra = dense_control(model, test, scores, ids)
    rng = np.random.default_rng(seed)
    real = rng.normal(size=test.shape).astype(np.float32)
    padded = np.pad(test, ((0, 0), (0, 80)))
    wide = type(model)(144, 5000, 10, 50, 10, seed=seed)
    extra["real_single"] = single_control(model, real)
    extra["padded_single"] = single_control(wide, padded)
    extra["real_batch"] = batch_times(lambda a: model.predict_batch(a, threads=1), real)
    # Whichever version runs second reloads the other version before continuing.
    baseline = folder / "baseline.mnet"
    if not baseline.exists():
        baseline.write_bytes(saved)
    else:
        other_bytes = baseline.read_bytes()
        if other_bytes != saved:
            raise ValueError("independent training changed the serialized model")
        model = type(model).from_bytes(other_bytes)
    for i in range(17):
        model.learn(real[i], i % 10)
    other = {}
    for rule in ("binary", "count", "decay"):
        probe = type(model)(64, 5003, 10, 50, 10, seed=seed, learning_rule=rule)
        for i, row in enumerate(test[:80]):
            probe.learn(row, i % 10)
        other[rule + "_scores"] = probe.predict_batch(test, threads=1)
        other[rule + "_state"] = np.frombuffer(probe.to_bytes(), np.uint8)
    np.savez(folder / (kind + ".npz"), **other, ids=np.concatenate(ids), sizes=list(map(len, ids)),
             scores=scores, checkpoint=np.frombuffer(saved, np.uint8),
             continued=np.frombuffer(model.to_bytes(), np.uint8),
             real=model.predict_batch(real, threads=1),
             padded=np.stack([wide.encode(row) for row in padded]))
    return extra, int((scores.argmax(axis=1) == truth).sum())


def single_control(model, x):
    rows = list(x)
    times = []
    for i in range(6):
        for row in rows:
            start = clock()
            out = model.predict(row)
            if i:
                times.append(clock() - start)
    return float(np.median(times)) / 1000


def worker(kind, seed, folder, package):
    with np.load(folder / "split.npz") as f:
        x, y, test, truth = (f[key] for key in ("x", "y", "test", "truth"))
    if kind == "mlp":
        import torch
        from torch import nn
        torch.set_num_threads(1)
        torch.manual_seed(seed)
        version = torch.__version__
        model = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 10))
        opt = torch.optim.SGD(model.parameters(), lr=0.05)
        loss = nn.CrossEntropyLoss()
        for row, target in zip(torch.from_numpy(x).split(1), torch.from_numpy(y).split(1)):
            opt.zero_grad(set_to_none=True)
            loss(model(row), target).backward()
            opt.step()
        model.eval()
        guard = torch.inference_mode
        inputs = torch.from_numpy(test)
        rows = list(inputs.split(1))
        predict = batch = model
    else:
        sys.path.insert(0, str(package))
        import mushroomnet as mn
        version = mn.__version__
        if version != {"old": "1.0.0", "new": "1.1.0"}[kind] or not Path(
                mn.__file__).resolve().is_relative_to(package.resolve()):
            raise RuntimeError(f"unexpected installation: {mn.__file__}, {version}")
        model = mn.MushroomBody(64, 5000, 10, 50, 10, seed=seed,
                                learning_rule="binary", adaptive_k=True)
        for row, target in zip(x, y.tolist()):
            model.learn(row, target)
        guard = nullcontext
        inputs = test
        rows = list(test)
        predict = model.predict
        batch = lambda a: model.predict_batch(a, threads=1)
    delays = []
    with guard():
        for row in rows[:100]:
            predict(row)
        for _ in range(10):
            for row in rows:
                start = clock()
                out = predict(row)
                delays.append(clock() - start)
        batches = batch_times(batch, inputs)
        if kind == "mlp":
            correct = int((np.array([int(model(a).argmax()) for a in rows]) == truth).sum())
            extra = {}
        else:
            if "torch" in sys.modules:
                raise RuntimeError("unexpected PyTorch import")
            extra, correct = verify(model, test, truth, seed, folder, kind)
            extra["storage_bytes"] = model.stats()["storage_bytes"]
    return dict(version=version, seed=seed, correct=correct, test=len(test),
                prediction_ns=delays, batch=batches, **extra)


def run(old, new, dest):
    import sklearn
    from sklearn.datasets import load_digits
    from sklearn.model_selection import train_test_split
    cpu = platform.processor()
    if sys.platform == "win32":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    digits = load_digits()
    packages = {"old": old, "new": new, "mlp": Path(".")}
    runs = {key: [] for key in packages}
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    for i, seed in enumerate((123, 456, 789)):
        x, test, y, truth = train_test_split(
            digits.data.astype(np.float32)/16, digits.target.astype(np.int64),
            test_size=.2, stratify=digits.target, random_state=seed)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            np.savez(folder / "split.npz", x=x, y=y, test=test, truth=truth)
            order = list(packages)
            for kind in order[i:] + order[:i]:
                data = subprocess.check_output([sys.executable, __file__, "--worker", kind,
                    str(seed), tmp, str(packages[kind])], env=env)
                runs[kind].append(json.loads(data))
            with np.load(folder / "old.npz") as a, np.load(folder / "new.npz") as b:
                for key in a.files:
                    np.testing.assert_array_equal(a[key], b[key], err_msg=f"{seed} {key}")
            print(f"seed {seed}: exact cross-version match", flush=True)
    summary = {}
    for name, rows in runs.items():
        times = np.concatenate([r["prediction_ns"] for r in rows])
        metrics = dict(median_us=float(np.median(times))/1000,
                       p95_us=float(np.percentile(times, 95))/1000, calls=len(times),
                       correct=sum(r["correct"] for r in rows), test=sum(r["test"] for r in rows))
        for key in ("batch", "real_batch", "projection_only", "real_single", "padded_single"):
            if key in rows[0]:
                metrics[key] = ({size: float(np.median([r[key][size] for r in rows]))
                                 for size in rows[0][key]} if isinstance(rows[0][key], dict)
                                else float(np.median([r[key] for r in rows])))
        summary[name] = metrics
        print(name, metrics)
    report = dict(cpu=cpu, os=platform.platform(), python=platform.python_version(),
                  numpy=np.__version__, sklearn=sklearn.__version__, threads=1,
                  units="microseconds per row except raw prediction_ns",
                  exact_cross_version=True, summary=summary, runs=runs)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(report, separators=(",", ":")) + "\n", encoding="utf8")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        print(json.dumps(worker(sys.argv[2], int(sys.argv[3]), Path(sys.argv[4]), Path(sys.argv[5]))))
    elif len(sys.argv) == 4:
        run(*map(Path, sys.argv[1:]))
    else:
        raise SystemExit(__doc__)
