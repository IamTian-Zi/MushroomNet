"""Reproduce the small-model CPU results. Install scikit-learn for the data step."""
import argparse
import csv
import json
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import numpy as np
import mushroomnet as mn

SEEDS = (123, 456, 789)


def process_memory():
    if sys.platform == "win32":
        import ctypes as c

        class Counters(c.Structure):
            _fields_ = [("cb", c.c_uint32), ("faults", c.c_uint32),
                        ("peak", c.c_size_t), ("rss", c.c_size_t),
                        ("other", c.c_size_t * 6)]

        counters = Counters()
        handle = c.windll.kernel32.GetCurrentProcess
        handle.restype = c.c_void_p
        if not c.windll.psapi.GetProcessMemoryInfo(
                c.c_void_p(handle()), c.byref(counters), c.sizeof(counters)):
            raise c.WinError()
        return dict(rss_bytes=counters.rss, peak_rss_bytes=counters.peak)
    if sys.platform.startswith("linux"):
        status = Path("/proc/self/status").read_text().splitlines()
        def size(key):
            return int(next(line for line in status if line.startswith(key)).split()[1]) * 1024
        return dict(rss_bytes=size("VmRSS:"), peak_rss_bytes=size("VmHWM:"))
    return {}


def cpu_name():
    if sys.platform == "win32":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            return winreg.QueryValueEx(key, "ProcessorNameString")[0]
    return platform.processor() or platform.machine()


def measure(seed, dataset, out):
    # Fresh child process, no sklearn or torch imports.
    with np.load(dataset) as data:
        x, y, test, truth = (data[k] for k in ("x", "y", "test", "truth"))
    model = mn.MushroomBody(64, output_dim=10, kc_dim=5000, fan_in=10, top_k=50,
                            learning_rule="binary", adaptive_k=True, seed=seed)
    empty = model.stats()["storage_bytes"]
    model.fit(x, y)
    stats = model.stats()
    assert empty == stats["storage_bytes"] == 150000
    predict = model.predict
    for row in test[:100]:
        predict(row)
    samples = []
    for _ in range(10):
        for row in test:
            start = perf_counter_ns()
            scores = predict(row)
            samples.append(perf_counter_ns() - start)
    usage = process_memory()
    scores = np.stack([predict(row) for row in test])
    np.testing.assert_array_equal(scores, model.predict_images(test.reshape(-1, 8, 8)))
    ties = (scores == scores.max(axis=1, keepdims=True)).sum(axis=1) > 1
    correct = scores.argmax(axis=1) == truth
    with (out / f"latency-{seed}.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(["call", "ns"])
        writer.writerows(enumerate(samples, 1))
    print(json.dumps(dict(seed=seed, train=len(y), test=len(truth),
                          correct=int(correct.sum()), strict=int((correct & ~ties).sum()),
                          ties=int(ties.sum()), storage_bytes=empty,
                          mean_k=stats["mean_write_k"], **usage)))


def run(out):
    import sklearn
    from sklearn.datasets import load_digits
    from sklearn.model_selection import train_test_split
    from sklearn.neighbors import KNeighborsClassifier
    out.mkdir(exist_ok=True, parents=True)
    data = load_digits()
    rows, timings = [], []
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "digits.npz"
        for seed in SEEDS:
            x, test, y, truth = train_test_split(data.data.astype(np.float32) / 16,
                data.target, stratify=data.target, test_size=0.2, random_state=seed)
            np.savez(path, x=x, y=y, test=test, truth=truth)
            raw = subprocess.check_output([sys.executable, "-I", __file__, str(out),
                                           "--worker", str(seed), str(path)])
            row = json.loads(raw)
            nn = KNeighborsClassifier(n_neighbors=1).fit(x, y)
            row["one_nn_correct"] = int((nn.predict(test) == truth).sum())
            rows.append(row)
            timings.extend(np.loadtxt(out / f"latency-{seed}.csv", delimiter=",",
                                      skiprows=1, usecols=1))
    total = sum(r["test"] for r in rows)
    rates = {k: sum(r[k] for r in rows) / total for k in ("correct", "strict", "ties", "one_nn_correct")}
    report = dict(mushroomnet=mn.__version__, python=platform.python_version(),
                  numpy=np.__version__, sklearn=sklearn.__version__, cpu=cpu_name(),
                  os=platform.platform(), calls=len(timings), warmup_per_seed=100,
                  median_us=float(np.median(timings)/1000),
                  p95_us=float(np.percentile(timings, 95)/1000), rates=rates, runs=rows)
    text = json.dumps(report, indent=2)
    (out / "cpu.json").write_text(text + "\n", encoding="utf8")
    print(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--worker", nargs=2)
    args = parser.parse_args()
    if args.worker:
        measure(int(args.worker[0]), args.worker[1], args.output)
    else:
        run(args.output)
