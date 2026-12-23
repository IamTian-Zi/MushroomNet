"""Summarize the paired runs. No new predictions or fitting in this step."""

import csv
import json
from pathlib import Path
from statistics import mean, median

import numpy as np


def correct(row):
    # At the two tangent headings +1 means nest on the right. Ties are not wins.
    return (row["right"] - row["left"]) * row["tangent"] > 0


def load(output, task, key, cfg):
    n, k, seed = key
    file = output / "raw" / f"{task}_{n}_{k}_{seed}.json"
    data = json.loads(file.read_text(encoding="utf-8"))
    if (data["n"], data["k"], data["seed"]) != key or data["config"] != cfg:
        raise ValueError(f"mismatched experiment settings: {file}")
    return data


def per_seed(run, bias, perf):
    cfg = run["config"]
    limit = cfg["false_threshold"]
    head = {key: run[key] for key in ("n", "k", "seed")}
    if ([c["writes"] for c in run["capacity"]] != cfg["checkpoints"]
            or any(len(c["novel"]) != cfg["novel_vectors"] for c in run["capacity"])
            or len(run["novel_maps"]) != 24*cfg["novel_maps"]
            or len(perf["predict_ns"]) != cfg["timing_repeats"]):
        raise ValueError("incomplete probe or timing records")
    curves = []
    for c in run["capacity"]:
        curves.append(dict(**head, writes=c["writes"], theoretical=c["independent"],
                           saturation=c["saturation"], novel_score=mean(c["novel"]),
                           false_rate=mean(v >= limit for v in c["novel"])))
    by_view = []
    for condition in dict.fromkeys(x["condition"] for x in run["views"]):
        views = [x for x in run["views"] if x["condition"] == condition]
        paths = [x for x in run["homing"] if x["condition"] == condition]
        paired = {pose(x) for x in paths}
        baseline = [x for x in run["homing"] if x["condition"] == "clean" and pose(x) in paired]
        if (len(views) != 24 or len({pose(x) for x in views}) != 24
                or len(paths) != (24 if condition == "clean" else len(cfg["perturbed_starts"]))
                or len(baseline) != len(paths)):
            raise ValueError("unexpected number of views or trials")
        by_view.append(dict(**head, condition=condition,
                            overlap=mean(x["common"]/head["k"] for x in views),
                            accuracy=mean(map(correct, views)), arrivals=sum(x["arrived"] for x in paths),
                            trials=len(paths), path_length=mean(x["length"] for x in paths),
                            reference_arrivals=sum(x["arrived"] for x in baseline),
                            reference_length=mean(x["length"] for x in baseline)))
    clean = next(row for row in by_view if row["condition"] == "clean")
    regular = [r for r in bias["natural"] if r["majority"] is None]
    rare = [r for r in bias["natural"] if r["majority"] == int(r["tangent"] < 0)]
    if (len(regular) != 24 or len(rare) != 24 or sorted(map(pose, regular)) != sorted(map(pose, rare))
            or len(bias["pairs"]) != 24):
        raise ValueError("unmatched majority controls")
    unfamiliar = [max(x[-2:]) for x in run["novel_maps"]]
    times = perf["predict_ns"]
    row = dict(**head, fraction=head["k"]/head["n"], visual_saturation=mean(run["saturation"]),
               novel_map_score=mean(unfamiliar), novel_map_false=mean(s >= limit for s in unfamiliar),
               accuracy=clean["accuracy"], arrivals=clean["arrivals"], trials=clean["trials"],
               path_length=clean["path_length"],
               pair_overlap=mean(r["common"]/head["k"] for r in bias["pairs"]),
               pair_wrong_share=mean(r["wrong_share"] for r in bias["pairs"]),
               pair_flips=mean(r["wrong_share"] > .5 for r in bias["pairs"]),
               count_balanced=mean(map(correct, regular)), count_rare=mean(map(correct, rare)),
               count_lost=mean(correct(a) and not correct(b) for a, b in
                               zip(sorted(regular, key=pose), sorted(rare, key=pose), strict=True)),
               storage_bytes=perf["storage_bytes"], peak_rss_bytes=perf["peak_rss_bytes"],
               median_ms=median(times)/1e6, p95_ms=float(np.percentile(times, 95))/1e6,
               predictions_per_s=1e9/mean(times))
    return row, curves, by_view


def pose(r):
    return r["start"], r["tangent"]


def aggregate(rows, by):
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row[name] for name in by), []).append(row)
    for group in groups.values():
        result = {name: group[0][name] for name in by}
        for name in group[0]:
            if name in by or name == "seed":
                continue
            values = [row[name] for row in group]
            if name in ("arrivals", "trials", "reference_arrivals"):
                result[name] = sum(values)
            elif name == "peak_rss_bytes":
                result[name] = max(values)
            else:
                result[name] = mean(values)
        yield result


def summarize(output, cfg, grid):
    runs, curves, views, paths, pairs, versions = [], [], [], [], [], set()
    for key in grid:
        run, bias, perf = [load(output, stage, key, cfg) for stage in ("run", "bias", "perf")]
        versions.update((r["version"], r["numpy"], r["python"], r["platform"])
                        for r in (run, bias, perf))
        row, c, v = per_seed(run, bias, perf)
        runs.append(row)
        curves.extend(c)
        views.extend(v)
        head = {name: row[name] for name in ("n", "k", "seed")}
        paths.extend(dict(**head, **trial) for trial in run["homing"])
        pairs.extend(dict(**head, **pair) for pair in bias["pairs"])
    if len(versions) != 1:
        raise ValueError("software versions differ across jobs")
    summary = dict(config=cfg, environment=dict(zip(("mushroomnet", "numpy", "python", "platform"),
                                                   versions.pop(), strict=True)),
                   settings=list(aggregate(runs, ("n", "k"))),
                   capacity=list(aggregate(curves, ("n", "k", "writes"))),
                   transfer=list(aggregate(views, ("n", "k", "condition"))))
    for name, rows in (("runs", runs), ("capacity", curves), ("transfer", views),
                       ("routes", paths), ("pairs", pairs), ("settings", summary["settings"])):
        with (output / f"{name}.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n",
                                         encoding="utf-8")
    template = (Path(__file__).resolve().parents[1] / "docs/report-templates/capacity_report.html").read_text(encoding="utf-8")
    report = template.replace("__DATA__", json.dumps(summary, allow_nan=False))
    (output / "capacity.html").write_text(report, encoding="utf-8")
    print(output / "capacity.html")
