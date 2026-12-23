"""Paired v0.3.0 vs v0.3.1 wheel comparison. Run from the project root."""

import argparse
import csv
import json
import multiprocessing as mp
from pathlib import Path
import platform
import statistics
import sys
from time import perf_counter_ns


def worker(conn, baseline):
    # Load each native extension in its own interpreter. Only one worker runs at a time.
    if baseline:
        sys.path.insert(0, str(baseline.resolve()))
    import mushroomnet as mn
    from mushroomnet.visual_homing import learn_frames, training_stream

    expected = "0.3.0" if baseline else "0.3.1"
    if mn.__version__ != expected:
        raise RuntimeError(f"expected {expected}, found {mn.__version__} at {mn.__file__}")
    model = mn.MushroomBody(seed=123)
    samples = [(x, y) for _, _, y, x in training_stream()]

    def legacy():
        for x, y in samples:
            before = model.predict(x)
            model.learn(x, y)
            after = model.predict(x)

    def reuse():
        for x, y in samples:
            state = model.forward(x)
            before = state.output
            state.learn(y)
            after = state.read()

    def predict():
        for x, _ in samples:
            model.predict(x)

    tasks = {"network": legacy if baseline else reuse,
             "camera_and_network": lambda: list(learn_frames(model)),
             "predict_only": predict}
    # Compare every observed score, the wiring and the learned synapses before timing.
    frames = list(learn_frames(model))
    if len(frames) != 192 or model.stats()["samples_seen"] != 192:
        raise RuntimeError("expected exactly 192 updates")
    conn.send(([vars(f) for f in frames], model.wiring.tobytes(), model.weights.tobytes()))
    while (name := conn.recv()) is not None:
        model.clear_memory()
        task = tasks[name]
        start = perf_counter_ns()
        result = task()
        elapsed = perf_counter_ns() - start
        del result
        if model.stats()["samples_seen"] != (0 if name == "predict_only" else 192):
            raise RuntimeError("unexpected write count")
        conn.send(elapsed / 1e6)


def compare(args):
    ctx = mp.get_context("spawn")
    workers = []
    rows = []
    try:
        for package in (args.baseline, None):
            parent, child = ctx.Pipe()
            proc = ctx.Process(target=worker, args=(child, package))
            proc.start()
            child.close()
            workers.append((parent, proc))
        old, new = [parent.recv() for parent, _ in workers]
        if old != new:
            raise RuntimeError("versions disagree on scores, wiring or final weights")
        for name in ("network", "camera_and_network", "predict_only"):
            for i in range(-args.warmup, args.rounds):
                order = (0, 1) if i % 2 == 0 else (1, 0)
                times = [None, None]
                for index in order:
                    pipe = workers[index][0]
                    pipe.send(name)
                    times[index] = pipe.recv()
                if i >= 0:
                    rows.append((name, i+1, "old" if order[0] == 0 else "new", *times))
    finally:
        for pipe, proc in workers:
            if proc.is_alive():
                try:
                    pipe.send(None)
                except (BrokenPipeError, EOFError):
                    pass
            pipe.close()
            proc.join()
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=Path("build/baseline030"))
    parser.add_argument("--output", type=Path, default=Path("results/v0.3.1"))
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--rounds", type=int, default=30)
    args = parser.parse_args()
    if args.rounds < 2 or args.warmup < 0:
        parser.error("need at least two rounds and nonnegative warmup")
    if not (args.baseline / "mushroomnet").is_dir():
        parser.error("install v0.3.0 with --target build/baseline030 first")
    rows = compare(args)
    import numpy as np
    summary = dict(python=platform.python_version(), numpy=np.__version__,
                   platform=platform.platform(), processor=platform.processor(),
                   versions=["0.3.0", "0.3.1"], seed=123, frames=192,
                   warmup=args.warmup, rounds=args.rounds, results={})
    for name in dict.fromkeys(row[0] for row in rows):
        old, new = zip(*(row[-2:] for row in rows if row[0] == name))
        a, b = statistics.median(old), statistics.median(new)
        summary["results"][name] = {
            "old_median_ms": a, "new_median_ms": b,
            "speedup": a / b, "time_saved_percent": (1 - b / a) * 100,
            "old_iqr_ms": np.percentile(old, [25, 75]).tolist(),
            "new_iqr_ms": np.percentile(new, [25, 75]).tolist(),
            "new_faster_pairs": sum(y < x for x, y in zip(old, new)),
        }
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "timings.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["scenario", "round", "first", "v0.3.0_ms", "v0.3.1_ms"])
        writer.writerows(rows)
    text = json.dumps(summary, indent=2)
    (args.output / "benchmark.json").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
