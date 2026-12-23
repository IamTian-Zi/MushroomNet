"""Paired, equal-write replay comparisons with a separate single-pass baseline."""

import argparse
import csv
import json
from pathlib import Path
import statistics
from time import perf_counter

import numpy as np
import sklearn
import torch
from torch.utils.data import ConcatDataset, DataLoader, Subset, TensorDataset

import mushroomnet as mn
from .classification import dataset


SEEDS = (123, 456, 789, 101, 202)
TASKS = ("digits", "wine", "digits_shift")
RULES = ("binary", "count", "decay")
METHODS = ("standard", "sequential", *mn.Trainer.STRATEGIES[1:])
CAPACITY = 2048


def prepare(task, seed):
    x, y, test, truth, _ = dataset("wine" if task == "wine" else "digits", seed)
    boundary = None
    if task == "digits_shift":
        order = np.argsort(y >= 5, kind="stable")
        x, y = x[order], y[order]
        boundary = int((y < 5).sum())
    train = TensorDataset(torch.from_numpy(x), torch.from_numpy(y))
    budget = 36 if task == "wine" else 256
    return train, test.reshape(len(test), -1), truth, boundary, budget


def run_one(task, seed, rule, method, prepared):
    train, test, truth, boundary, budget = prepared
    n = len(train)
    if method == "sequential":
        train = ConcatDataset((train, Subset(train, range(budget))))
    loader = DataLoader(train, batch_size=64, shuffle=False)
    model = mn.MushroomBody(input_dim=test.shape[1], output_dim=3 if task == "wine" else 10,
                            learning_rule=rule, seed=seed)
    trainer = mn.Trainer(model, strategy="standard" if method == "sequential" else method,
                         replay_size=CAPACITY, replay_ratio=budget/n, seed=seed)
    key = dict(task=task, seed=seed, rule=rule, method=method)
    total = n if method == "standard" else n+budget
    checkpoints = {n*i//4 for i in range(1, 5)}
    checkpoints.update(n+budget*i//4 for i in range(1, 5))
    if boundary is not None:
        checkpoints.add(boundary)
    results, elapsed_eval, first_pass = {}, 0., None

    def measure(step):
        nonlocal elapsed_eval, first_pass
        if step not in checkpoints:
            return
        start = perf_counter()
        if step == n:
            first_pass = model.to_bytes()
        scores = model.predict_batch(test, threads=1)
        ok = scores.argmax(axis=1) == truth
        tie = (scores == scores.max(axis=1, keepdims=True)).sum(axis=1) > 1
        results[step] = (ok, tie)
        elapsed_eval += perf_counter()-start

    start = perf_counter()
    trainer.fit(loader, on_step=measure)
    train_ms = (perf_counter()-start-elapsed_eval)*1000
    stats = trainer.history[-1]
    if model.stats()["samples_seen"] != total or stats.observed+stats.replayed != total:
        raise AssertionError("unexpected training budget")
    # The reference is fixed before the new classes appear, or before replay
    # in the two i.i.d. experiments. Test results never enter the trainer.
    ref = results[boundary or n][0].copy()
    if boundary is not None:
        ref &= truth < 5
    curve = []
    for step, (ok, tie) in results.items():
        curve.append(dict(**key, step=step, accuracy=float(ok.mean()),
                          strict=float((ok & ~tie).mean()), tie=float(tie.mean())))
    ok, tie = results[total]
    counts = [stats.replay_counts.get(k, 0) for k in range(model.output_dim)]
    summary = dict(**key, train=n, test=len(truth), writes=total, extra=total-n,
                   accuracy=float(ok.mean()), strict=float((ok & ~tie).mean()),
                   tie=float(tie.mean()), reference=int(ref.sum()), retained=int((ref & ok).sum()),
                   old_accuracy=float(ok[truth < 5].mean()) if boundary else None,
                   new_accuracy=float(ok[truth >= 5].mean()) if boundary else None,
                   buffer_bytes=stats.buffer_bytes, train_ms=train_ms,
                   replay_counts=json.dumps(counts))
    return summary, curve, first_pass


def summarize(rows, curves):
    out = {}
    for task in TASKS:
        out[task] = {}
        for rule in RULES:
            out[task][rule] = {}
            ref = {r["seed"]: r["accuracy"] for r in rows if r["task"] == task
                   and r["rule"] == rule and r["method"] == "sequential"}
            for method in METHODS:
                def match(r):
                    return (r["task"], r["rule"], r["method"]) == (task, rule, method)
                selected = list(filter(match, rows))
                points = list(filter(match, curves))
                # The shift boundary varies slightly with stratification. Keep
                # it in curves.csv for retention, plot only shared write counts.
                common = set.intersection(*({p["step"] for p in points if p["seed"] == seed}
                                            for seed in SEEDS))
                metrics = {k: statistics.mean(r[k] for r in selected)
                           for k in ("accuracy", "strict", "tie", "old_accuracy", "new_accuracy")
                           if selected[0][k] is not None}
                metrics.update(retention=sum(r["retained"] for r in selected) /
                               sum(r["reference"] for r in selected),
                               train_ms=statistics.median(r["train_ms"] for r in selected),
                               buffer_bytes=selected[0]["buffer_bytes"],
                               writes=selected[0]["writes"],
                               accuracy_sd=statistics.stdev(r["accuracy"] for r in selected),
                               wins_vs_sequential=sum(r["accuracy"] > ref[r["seed"]] for r in selected),
                               curve=[[s, statistics.mean(r["accuracy"] for r in points if r["step"] == s)]
                                      for s in sorted(common)])
                out[task][rule][method] = metrics
    return out


def report(out):
    template = (Path(__file__).resolve().parents[1] / "docs/report-templates/training.html").read_text(encoding="utf-8")
    data = (out / "summary.json").read_text(encoding="utf-8")
    (out / "training.html").write_text(template.replace("__RESULTS__", data.replace("<", "\\u003c")),
                                       encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/v0.9.1"))
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    out = args.output
    if args.report_only:
        report(out)
        return
    torch.set_num_threads(1)
    rows, curves = [], []
    for task in TASKS:
        for seed in SEEDS:
            prepared = prepare(task, seed)
            for rule in RULES:
                reference = None
                for method in np.random.default_rng(seed).permutation(METHODS).tolist():
                    row, curve, first_pass = run_one(task, seed, rule, method, prepared)
                    if reference is not None and reference != first_pass:
                        raise AssertionError("strategies differ before replay")
                    reference = first_pass
                    rows.append(row)
                    curves.extend(curve)
            print(task, seed, "completed", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    for name, items in (("runs", rows), ("curves", curves)):
        with (out / f"{name}.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(items[0]))
            writer.writeheader()
            writer.writerows(items)
    meta = dict(version=mn.__version__, torch=torch.__version__, numpy=np.__version__,
                sklearn=sklearn.__version__, seeds=SEEDS, decay=.95, capacity=CAPACITY,
                methods=METHODS, runs=len(rows), results=summarize(rows, curves))
    (out / "summary.json").write_text(json.dumps(meta, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    report(out)


if __name__ == "__main__":
    main()
