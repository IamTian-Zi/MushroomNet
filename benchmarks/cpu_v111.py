"""Paired batch timings. Run with OLD_TARGET NEW_TARGET OUTPUT.json.

Use separate pip --target installations for the two MushroomNet versions.
The coordinator alternates resident workers. Only one runs a timed block at
a time, with all interprocess communication outside the timed region.
"""
from contextlib import ExitStack, nullcontext
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
from time import perf_counter_ns as clock

import numpy as np


def check_memory(mn, seed, x, y, test, folder, version, baseline):
    checks = {}
    for rule in ("count", "decay", "binary"):
        model = mn.MushroomBody(64, 5000, 10, 50, 10, seed=seed, learning_rule=rule)
        checks[rule + "_training"] = model.learn_batch(x, y)
        saved = model.to_bytes()
        checks[rule + "_saved"] = np.frombuffer(saved, np.uint8)
        rows = [model.encode(row) for row in test]
        checks[rule + "_ids"] = np.concatenate(rows)
        checks[rule + "_sizes"] = list(map(len, rows))
        expected = np.stack([model.predict(row) for row in test])
        for threads, simd in [(1, False), (1, True), (3, True), (0, True)]:
            np.testing.assert_array_equal(
                model.predict_batch(test, threads=threads, simd=simd), expected)
        checks[rule + "_scores"] = expected
        if model.to_bytes() != saved:
            raise RuntimeError("inference changed memory")
        state = folder / (rule + ".mnet")
        if version == baseline:
            state.write_bytes(saved)
        restored = mn.MushroomBody.from_bytes(state.read_bytes())
        checks[rule + "_continued"] = restored.learn_batch(x[:17], y[:17])
        checks[rule + "_final"] = np.frombuffer(restored.to_bytes(), np.uint8)
    normal = np.random.default_rng(seed).normal(size=test.shape).astype(np.float32)
    checks["normal"] = model.predict_batch(normal, threads=1)
    checks["normal64"] = model.predict_batch(
        np.random.default_rng(seed + 1).normal(size=test.shape), threads=1)
    np.savez(folder / (version + ".npz"), **checks)
    return model, normal


def worker(target, version, folder, seed, baseline, scenario):
    with np.load(folder / "split.npz") as data:
        x, y, test, truth = (data[k] for k in ("x", "y", "test", "truth"))
    if version == "mlp":
        import torch
        from torch import nn
        torch.set_num_threads(1)
        torch.manual_seed(seed)
        model = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 10))
        opt = torch.optim.SGD(model.parameters(), lr=.05)
        loss = nn.CrossEntropyLoss()
        for row, label in zip(torch.from_numpy(x).split(1), torch.from_numpy(y).split(1)):
            opt.zero_grad(set_to_none=True)
            loss(model(row), label).backward()
            opt.step()
        model.eval()
        context = torch.inference_mode()
        test = torch.from_numpy(test)
        single, predict = model, model
        actual = torch.__version__
    else:
        sys.path.insert(0, str(target))
        import mushroomnet as mn
        actual = mn.__version__
        if actual != version or not Path(mn.__file__).resolve().is_relative_to(target.resolve()):
            raise RuntimeError(f"unexpected installation: {mn.__file__} {actual}")
        model, normal = check_memory(mn, seed, x, y, test, folder, version, baseline)
        single = model.predict

        def predict(rows):
            return model.predict_batch(rows, threads=1)

        context = nullcontext()
    with context:
        individual = list(test.split(1)) if version == "mlp" else list(test)
        correct = sum(int(single(row).argmax()) == t for row, t in zip(individual, truth))
        cases = {}
        for size in (2, 4, 16, 32, 128, 256):
            cases[str(size)] = (predict, test[:size], size)
        if version != "mlp":
            cases["normal256"] = (predict, normal[:256], 256)
            cases["auto128"] = (model.predict_batch, test[:128], 128)
            cases["auto256"] = (model.predict_batch, test[:256], 256)
        if scenario == "standardized":
            rng = np.random.default_rng(seed)
            normal32 = rng.normal(size=test.shape).astype(np.float32)
            normal64 = np.random.default_rng(seed + 1).normal(size=test.shape)
            if version == "mlp":
                import copy
                normal32 = torch.from_numpy(normal32)
                normal64 = torch.from_numpy(normal64)
                double_predict = copy.deepcopy(model).double()
            else:
                double_predict = predict
                for rows in (normal32, normal64):
                    np.testing.assert_array_equal(predict(rows),
                        model.predict_batch(rows, threads=1, simd=False))
            cases["8"] = (predict, test[:8], 8)
            cases["normal256"] = (predict, normal32[:256], 256)
            cases["normal64_256"] = (double_predict, normal64[:256], 256)
        print(json.dumps(dict(version=actual, correct=int(correct))), flush=True)
        for line in sys.stdin:
            if line.strip() == "stop":
                return
            delays = []
            for row in individual:
                start = clock()
                out = single(row)
                delays.append(clock() - start)
            times = {"single": float(np.median(delays)) / 1000}
            for key, (fn, arg, n) in cases.items():
                for _ in range(3):
                    fn(arg)
                samples = []
                for _ in range(31 if n <= 32 else 11):
                    start = clock()
                    out = fn(arg)
                    samples.append(clock() - start)
                times[key] = float(np.median(samples)) / (1000 * n)
            print(json.dumps(times), flush=True)


def run(old, new, dest, *, baseline="1.1.0", candidate="1.1.1", scenario="digits"):
    import sklearn
    from sklearn.datasets import load_digits
    from sklearn.model_selection import train_test_split
    cpu = platform.processor()
    if sys.platform == "win32":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
    digits = load_digits()
    targets = {baseline: old, candidate: new, "mlp": Path(".")}
    runs = []
    for seed in (123, 456, 789):
        x, test, y, truth = train_test_split(
            digits.data.astype(np.float32)/16, digits.target.astype(np.int64),
            test_size=.2, stratify=digits.target, random_state=seed)
        if scenario == "standardized":
            from sklearn.preprocessing import StandardScaler
            scaler = StandardScaler().fit(x)
            x, test = scaler.transform(x), scaler.transform(test)
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            folder = Path(tmp)
            np.savez(folder / "split.npz", x=x, y=y, test=test, truth=truth)
            workers, records = {}, {}
            for version, path in targets.items():
                p = stack.enter_context(subprocess.Popen(
                    [sys.executable, __file__, "--worker", str(path), version, tmp, str(seed),
                     baseline, scenario],
                    env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True))
                workers[version] = p
                records[version] = dict(**json.loads(p.stdout.readline()), blocks=[])
            with np.load(folder / (baseline+".npz")) as a, np.load(folder / (candidate+".npz")) as b:
                for key in a.files:
                    np.testing.assert_array_equal(a[key], b[key], err_msg=f"{seed} {key}")
            order = list(workers)
            for i in range(9):
                for version in order:
                    p = workers[version]
                    print("time", file=p.stdin, flush=True)
                    records[version]["blocks"].append(json.loads(p.stdout.readline()))
                order = order[1:] + order[:1]
            for p in workers.values():
                print("stop", file=p.stdin, flush=True)
                if p.wait():
                    raise RuntimeError("worker failed")
        print(seed, "exact match", flush=True)
        runs.append(dict(seed=seed, models=records))
    summary = {}
    for version in targets:
        blocks = [b for r in runs for b in r["models"][version]["blocks"]]
        summary[version] = dict(
            correct=sum(r["models"][version]["correct"] for r in runs),
            median_us={k: float(np.median([b[k] for b in blocks])) for k in blocks[0]})
    report = dict(cpu=cpu, os=platform.platform(), python=platform.python_version(),
                  numpy=np.__version__, sklearn=sklearn.__version__, summary=summary,
                  exact_cross_version=True, scenario=scenario, runs=runs)
    print(json.dumps(summary, indent=2))
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        worker(Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4]), int(sys.argv[5]), *sys.argv[6:])
    elif len(sys.argv) == 4:
        run(*map(Path, sys.argv[1:]))
    else:
        raise SystemExit(__doc__)
