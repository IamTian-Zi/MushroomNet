"""CPU online learning on Digits. Run python compare.py to write comparison.json.

Install mushroomnet==1.0.0, a CPU build of torch, numpy and scikit-learn.
Use Windows or Linux. The coordinator alone loads scikit-learn.
"""
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
from time import perf_counter_ns as clock

import numpy as np


def working_set():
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
        return counters.rss
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) * 1024
    raise RuntimeError("RSS unavailable")


def worker(kind, seed, data):
    from contextlib import nullcontext
    with np.load(data) as f:
        x, y, test, truth = (f[k] for k in ("x", "y", "test", "truth"))
    if kind == "mushroomnet":
        import mushroomnet as mn
        version = mn.__version__

        def create():
            model = mn.MushroomBody(64, output_dim=10, kc_dim=5000, fan_in=10,
                                    top_k=50, learning_rule="binary", adaptive_k=True, seed=seed)
            return model, model.learn

        training = list(zip(x, y.tolist()))
        testing = list(test)
        guard = nullcontext
    else:
        import torch
        from torch import nn
        torch.set_num_threads(1)
        version = torch.__version__

        def create():
            torch.manual_seed(seed)
            model = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 10))
            optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
            loss = nn.CrossEntropyLoss()

            def update(row, target):
                optimizer.zero_grad(set_to_none=True)
                loss(model(row), target).backward()
                optimizer.step()
            return model, update

        training = list(zip(torch.from_numpy(x).split(1), torch.from_numpy(y).split(1)))
        testing = list(torch.from_numpy(test).split(1))
        guard = torch.inference_mode

    # Discard the warm-up model. Neither model receives extra labeled data.
    warm, step = create()
    for row, target in training[:100]:
        step(row, target)
    del step, warm
    model, step = create()
    start = clock()
    for row, target in training:
        step(row, target)
    train_ms = (clock() - start) / 1e6
    if kind == "mushroomnet":
        assert "torch" not in sys.modules
        storage = model.stats()["storage_bytes"]
        predict = model.predict
    else:
        model.eval()
        storage = sum(p.numel() * p.element_size() for p in model.parameters())
        predict = model
    delays = []
    with guard():
        for row in testing[:100]:
            predict(row)
        for _ in range(10):
            for row in testing:
                start = clock()
                scores = predict(row)
                delays.append(clock() - start)
        rss = working_set()
        labels = np.array([int(predict(row).argmax()) for row in testing])
    return dict(seed=seed, version=version, train_ms=train_ms, rss_bytes=rss,
                storage_bytes=storage, correct=int((labels == truth).sum()),
                train=len(training), test=len(testing), prediction_ns=delays)


def run():
    import sklearn
    from sklearn.datasets import load_digits
    from sklearn.model_selection import train_test_split
    cpu = platform.processor()
    if sys.platform == "win32":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    results = dict(cpu=cpu, os=platform.platform(), python=platform.python_version(),
                   numpy=np.__version__, sklearn=sklearn.__version__,
                   protocol="Digits / stratified 80:20 / batch 1 / one pass / CPU",
                   models={})
    examples = load_digits()
    methods = ("mushroomnet", "pytorch_mlp")
    with tempfile.TemporaryDirectory() as tmp:
        file = Path(tmp) / "split.npz"
        for i, seed in enumerate((123, 456, 789)):
            x, test, y, truth = train_test_split(
                examples.data.astype(np.float32) / 16, examples.target.astype(np.int64),
                test_size=0.2, stratify=examples.target, random_state=seed)
            np.savez(file, x=x, y=y, test=test, truth=truth)
            for kind in (methods if i % 2 == 0 else methods[::-1]):
                raw = subprocess.check_output(
                    [sys.executable, __file__, kind, str(seed), str(file)],
                    env=dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                             OPENBLAS_NUM_THREADS="1"))
                results["models"].setdefault(kind, {"runs": []})["runs"].append(json.loads(raw))
    for name, method in results["models"].items():
        runs = method["runs"]
        delays = np.concatenate([r["prediction_ns"] for r in runs])
        method["summary"] = dict(
            train_ms=float(np.median([r["train_ms"] for r in runs])),
            rss_mib=float(np.median([r["rss_bytes"] for r in runs])) / 2**20,
            storage_kib=runs[0]["storage_bytes"] / 1024,
            accuracy=sum(r["correct"] for r in runs)/sum(r["test"] for r in runs),
            median_us=float(np.median(delays))/1000, p95_us=float(np.percentile(delays, 95))/1000,
            calls=len(delays))
        print(name, method["summary"], flush=True)
    Path("comparison.json").write_text(json.dumps(results) + "\n", encoding="utf8")


if __name__ == "__main__":
    if len(sys.argv) == 1:
        run()
    else:
        print(json.dumps(worker(sys.argv[1], int(sys.argv[2]), sys.argv[3])))
