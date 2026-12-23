"""Compare the installed wheel with v0.7.0 in isolated processes on the same machine."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import lru_cache
import json
import os
from pathlib import Path
import platform
import random
import statistics
import subprocess
import sys
from time import perf_counter_ns


MODES = {"v07": None, "single": None, "scalar": (1, False), "simd1": (1, True),
         "simd2": (2, True), "simd4": (4, True), "simd8": (8, True), "auto": (0, True)}
BATCHES = (1, 16, 64, 256, 1024)


def peak_bytes():
    """Process high-water mark. Includes interpreter, model, features and native buffers."""
    if sys.platform != "win32":
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return peak if sys.platform == "darwin" else peak * 1024
    import ctypes as ct
    from ctypes import wintypes

    class Counters(ct.Structure):
        _fields_ = [("size", wintypes.DWORD), ("faults", wintypes.DWORD),
                    ("peak", ct.c_size_t), ("rest", ct.c_size_t * 7)]

    query = ct.windll.psapi.GetProcessMemoryInfo
    query.argtypes = [wintypes.HANDLE, ct.POINTER(Counters), wintypes.DWORD]
    fields = Counters()
    fields.size = ct.sizeof(fields)
    if not query(wintypes.HANDLE(-1), ct.byref(fields), fields.size):
        raise ct.WinError()
    return fields.peak


@lru_cache(maxsize=None)
def fixture(baseline, kc, n):
    if baseline and str(baseline.resolve()) not in sys.path:
        sys.path.insert(0, str(baseline.resolve()))
    import numpy as np
    import mushroomnet as mn
    from mushroomnet.visual_homing import training_stream

    expected = "0.7.0" if baseline else "0.8.0"
    if mn.__version__ != expected:
        raise RuntimeError(f"expected {expected}, found {mn.__version__}")
    rng = np.random.default_rng(8001)
    x = rng.standard_normal((n, 750), dtype=np.float32)
    model = mn.MushroomBody(kc_dim=kc)
    # Large-KC memory probe starts empty to avoid a high-water mark from training.
    if kc == 5000:
        for _, _, side, frame in training_stream():
            model.learn(frame, side)
    return model, x


def task_for(model, x, mode):
    import numpy as np
    if MODES[mode] is None:
        def task():
            return np.stack([model.predict(row) for row in x])
    else:
        threads, simd = MODES[mode]
        def task():
            return model.predict_batch(x, threads=threads, simd=simd)

    return task


def timed(baseline, kc, n, mode):
    model, x = fixture(baseline if mode == "v07" else None, kc, n)
    task = task_for(model, x, mode)
    loops = max(1, 256 // n) if kc == 5000 else 1
    start = perf_counter_ns()
    for _ in range(loops):
        task()
    return (perf_counter_ns() - start) / loops / 1e3, loops


def measure(args):
    import numpy as np
    mode = args.mode
    model, x = fixture(args.baseline if mode == "v07" else None, args.kc, args.batch)
    task = task_for(model, x, mode)
    before = peak_bytes()
    result = task()
    peak = peak_bytes()
    # Exact output and ordered active IDs across both wheels. Keep validation
    # allocations outside the measured peak and the timed region.
    reference = np.stack([model.predict(row) for row in x])
    np.testing.assert_array_equal(result, reference)
    ids = [model.encode(row).tobytes().hex() for row in x[:16]]
    return dict(peak=peak, before=before,
                numpy=np.__version__, simd=mode != "v07" and model.simd_available(),
                outputs=result.tobytes().hex(), ids=ids)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=Path("build/baseline070"))
    parser.add_argument("--output", type=Path, default=Path("results/v0.8"))
    parser.add_argument("--rounds", type=int, default=11)
    parser.add_argument("--report-only", action="store_true",
                        help="rebuild the HTML report from the existing summary")
    parser.add_argument("--mode", choices=MODES, help=argparse.SUPPRESS)
    parser.add_argument("--batch", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--kc", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.report_only:
        report(args.output)
        return
    if args.rounds < 3:
        parser.error("at least three rounds required")
    if args.mode:
        print(json.dumps(measure(args)))
        return
    if not (args.baseline / "mushroomnet").is_dir():
        parser.error("install v0.7.0 into build/baseline070 using --target")
    cases = [(5000, n, mode) for n in BATCHES for mode in MODES]
    cases.extend((1_000_000, 1, mode) for mode in ("v07", "single"))
    random.Random(80).shuffle(cases)
    records, results, references, memory = [], [], {}, {}
    avx2 = False
    for index, (kc, n, mode) in enumerate(cases, 1):
        cmd = [sys.executable, "-I", str(Path(__file__).resolve()), "--mode", mode,
               "--baseline", str(args.baseline), "--rounds", str(args.rounds),
               "--batch", str(n), "--kc", str(kc)]
        run = json.loads(subprocess.check_output(cmd, text=True))
        fingerprint = run["outputs"], run["ids"]
        if references.setdefault((kc, n), fingerprint) != fingerprint:
            raise AssertionError(f"wheel mismatch at {kc} KCs, batch {n}, mode {mode}")
        avx2 |= run["simd"]
        memory[kc, n, mode] = dict(peak_bytes=run["peak"], pre_inference_peak_bytes=run["before"])
        if index % 10 == 0:
            print(f"Validated {index}/{len(cases)} peak memory runs", flush=True)

    # Keep versions isolated and wait for each request before timing the next.
    # Only the inference call is timed, never process startup or communication.
    samples = {case: [] for case in cases}
    order = random.Random(81)
    with ProcessPoolExecutor(1) as old, ProcessPoolExecutor(1) as new:
        for trial in range(-2, args.rounds):
            order.shuffle(cases)
            for position, (kc, n, mode) in enumerate(cases):
                worker = old if mode == "v07" else new
                us, loops = worker.submit(timed, args.baseline, kc, n, mode).result()
                if trial >= 0:
                    samples[kc, n, mode].append(us)
                    records.append(dict(kc=kc, batch=n, mode=mode, trial=trial+1,
                                        position=position, calls=loops, us=us))
    for (kc, n, mode), values in samples.items():
        latency = statistics.median(values)
        results.append(dict(kc=kc, batch=n, mode=mode, median_us=latency, fps=1e6*n/latency,
                            **memory[kc, n, mode]))
    baseline = {(r["kc"], r["batch"]): r["median_us"] for r in results if r["mode"] == "v07"}
    results.sort(key=lambda r: (r["kc"], r["batch"], list(MODES).index(r["mode"])))
    for r in results:
        r["speedup"] = baseline[r["kc"], r["batch"]] / r["median_us"]
    meta = dict(python=platform.python_version(), numpy=run["numpy"], platform=platform.platform(),
                cpu=platform.processor(), logical_cpus=os.cpu_count(), avx2=avx2, rounds=args.rounds,
                warmup=2, feature_seed=8001, model_seed=123, modes=MODES, results=results)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, rows in (("timings", records), ("batch", results)):
        with (args.output / f"{name}.csv").open("w", newline="", encoding="utf-8") as fp:
            writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (args.output / "summary.json").write_text(json.dumps(meta, indent=2)+"\n", encoding="utf-8")
    report(args.output)


def report(folder):
    template = (Path(__file__).resolve().parents[1] / "docs/report-templates/batch.html").read_text(encoding="utf-8")
    data = (folder / "summary.json").read_text(encoding="utf-8")
    (folder / "batch.html").write_text(template.replace("__DATA__", data), encoding="utf-8")


if __name__ == "__main__":
    main()
