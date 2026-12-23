"""Calibrate on one set of poses, projections and layouts, then freeze and test."""

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import asdict
import json
import math
from pathlib import Path

import numpy as np

import mushroomnet as mn
from mushroomnet.visual_homing import LANDMARKS, camera, training_stream


SPLITS = {
    "validation": dict(seeds=[101, 202, 303], map_seed=61001, maps=24, phase=0.5),
    "test": dict(seeds=[123, 456, 789], map_seed=62001, maps=48, phase=0),
}
OFFSETS = (-10, 0, 10)
MAX_FALSE_REJECT = 0.05


def layouts(seed, count):
    rng = np.random.default_rng(seed)
    radii = np.hypot(*LANDMARKS[:, :2].T)
    for i in range(count):
        scene = LANDMARKS.copy()
        angles = rng.uniform(0, math.tau, len(scene))
        scene[:, 0] = radii * np.cos(angles)
        scene[:, 1] = radii * np.sin(angles)
        yield i, scene


def views(scene, phase, offsets):
    for i in range(12):
        t = (i + phase) * math.tau / 12
        for side in (0, 1):
            for offset in offsets:
                heading = t + (2 * side - 1) * math.pi / 2 + math.radians(offset)
                x = camera(3 * math.cos(t), 3 * math.sin(t), heading, landmarks=scene)
                yield i + 1, side, offset, x


def samples(split):
    cfg = SPLITS[split]
    for start, side, offset, x in views(LANDMARKS, cfg["phase"], OFFSETS):
        yield "known", 0, start, side, offset, x
    for index, scene in layouts(cfg["map_seed"], cfg["maps"]):
        for start, side, offset, x in views(scene, cfg["phase"], OFFSETS):
            yield "novel", index, start, side, offset, x
    if split == "test":
        for index, scene in layouts(7241, 3):
            for start, side, offset, x in views(scene, 0, (0,)):
                yield "historical", index, start, side, offset, x
        for start, side, offset, x in views(LANDMARKS, 0, (-45, -30, 30, 45)):
            yield "stress", 0, start, side, offset, x


def fit(seed, rule):
    model = mn.MushroomBody(seed=seed, learning_rule=rule)
    for _, _, side, x in training_stream():
        model.learn(x, side)
    return model


def calibrate(known, novel, *, joint=True):
    """Search in percentage points. Ties favor fewer familiar rejections, then lower thresholds."""
    grid = np.arange(101) / 100

    def counts(data):
        familiarity, confidence = np.asarray(data).T
        # Rows are minimum familiarity, columns are minimum confidence.
        f = (familiarity[:, None] + 1e-12 >= grid).astype(np.int64)
        c = (confidence[:, None] + 1e-12 >= grid) & (confidence[:, None] > 0)
        return f.T @ c

    kept, false_accepts = counts(known), counts(novel)
    feasible = kept >= (1 - MAX_FALSE_REJECT) * len(known)
    if not joint:
        feasible[:, 1:] = False
    options = [(false_accepts[i, j], -kept[i, j], i, j) for i, j in zip(*np.where(feasible))]
    if not options:
        raise ValueError("No policy meets the familiar rejection budget")
    _, _, i, j = min(options)
    return dict(min_familiarity=float(grid[i]), min_confidence=float(grid[j]))


def collect(split, rule, inputs, policies):
    for seed in SPLITS[split]["seeds"]:
        model = fit(seed, rule)
        for group, index, start, side, offset, x in inputs:
            state = model.forward(x)
            left, right = map(float, state.output)
            row = dict(split=split, rule=rule, seed=seed, group=group, scene=index, start=start,
                       side=side, offset=offset, k=state.k, left=left, right=right,
                       novelty=state.novelty, conflict=state.conflict, confidence=state.confidence,
                       default=state.reason)
            if rule == "binary":
                row["legacy"] = "accepted" if max(left, right) >= 0.5 else "novel"
            for name, policy in policies.items():
                row[name] = state.decide(policy).reason
            yield row


def score(rows, key, known):
    reasons = Counter(row[key] for row in rows)
    n = len(rows)
    accepted = reasons["accepted"]
    result = dict(n=n, accepted=accepted, rejected=n-accepted, accept_rate=accepted/n,
                  reject_rate=(n-accepted)/n, reasons=dict(reasons))
    if known:
        # Equal scores do not establish a direction, even in the historical baseline.
        correct = sum(r[key] == "accepted" and r["left"] != r["right"] and
                      int(r["right"] > r["left"]) == r["side"] for r in rows)
        result.update(correct=correct, wrong=accepted-correct,
                      accuracy=correct/accepted if accepted else None)
    return result


def four_views(rows, key):
    groups = defaultdict(list)
    for r in rows:
        block = (r["seed"], r["scene"], r["side"], r["offset"], (r["start"]-1)//4)
        groups[block].append(r[key] != "accepted")
    if any(len(g) != 4 for g in groups.values()):
        raise ValueError("Incomplete four-view block")
    rejected = sum(sum(g) >= 2 for g in groups.values())
    return dict(n=len(groups), rejected=rejected, reject_rate=rejected/len(groups))


def auc(known, novel, field):
    """Probability that a novel view ranks higher in novelty, half credit for a tie."""
    ref = np.sort([r[field] for r in known])
    queries = [r[field] for r in novel]
    return float((np.searchsorted(ref, queries) +
                  np.searchsorted(ref, queries, side="right")).mean() / (2*len(ref)))


def evaluate(rows, keys):
    groups = defaultdict(list)
    for r in rows:
        groups[r["group"]].append(r)
    result = {"novelty_auc": auc(groups["known"], groups["novel"], "novelty")}
    for key in keys:
        metrics = {}
        for group, subset in groups.items():
            metrics[group] = score(subset, key, group in ("known", "stress"))
            metrics[group]["four_views"] = four_views(subset, key)
        metrics["clean"] = score([r for r in groups["known"] if not r["offset"]], key, True)
        result[key] = metrics
    return result


def report_data(rows):
    """Integer percentage bins are sufficient for the two 1%-step controls."""
    groups = defaultdict(Counter)
    for r in rows:
        f = math.floor((1-r["novelty"]+1e-12)*100)
        c = math.floor((r["confidence"]+1e-12)*100) if r["confidence"] else -1
        correct = int((r["right"] > r["left"]) == r["side"])
        groups[r["group"]][f, c, correct] += 1
    return {group: [[*key, count] for key, count in bins.items()] for group, bins in groups.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/v0.6"))
    out = parser.parse_args().output
    out.mkdir(exist_ok=True, parents=True)
    summary = dict(version=mn.__version__, splits=SPLITS, offsets=OFFSETS,
                   max_validation_false_reject=MAX_FALSE_REJECT,
                   rules={})
    validation = list(samples("validation"))
    policies, bins = {}, {}
    for rule in ("binary", "count", "decay"):
        rows = list(collect("validation", rule, validation, {}))
        scores = defaultdict(list)
        for r in rows:
            scores[r["group"]].append((1-r["novelty"], r["confidence"]))
        policies[rule] = {name: mn.RejectionPolicy(**calibrate(scores["known"], scores["novel"],
                                                               joint=joint))
                          for name, joint in (("coverage_only", False), ("joint", True))}
        if rule != "binary":
            policies[rule]["binary_thresholds"] = policies["binary"]["joint"]
        default = mn.MushroomBody(learning_rule=rule).policy
        summary["rules"][rule] = {"default": asdict(default),
                                  "policies": {k: asdict(v) for k, v in policies[rule].items()}}
        print(rule, policies[rule], flush=True)

    # Freeze all policies before generating any held-out layouts.
    with (out / "predictions.csv").open("w", encoding="utf-8", newline="") as fp:
        writer = None
        for split, inputs in (("validation", validation), ("test", list(samples("test")))):
            for rule, chosen in policies.items():
                rows = list(collect(split, rule, inputs, chosen))
                if writer is None:
                    writer = csv.DictWriter(fp, fieldnames=[*rows[0], "binary_thresholds"])
                    writer.writeheader()
                writer.writerows(rows)
                keys = (["legacy"] if rule == "binary" else []) + ["default", *chosen]
                metrics = evaluate(rows, keys)
                summary["rules"][rule][split] = metrics
                if split == "test":
                    bins[rule] = report_data(rows)
                for key in keys:
                    m = metrics[key]
                    print(split, rule, key, "known rejected", m["known"]["rejected"],
                          "novel accepted", f'{m["novel"]["accept_rate"]:.2%}')
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n",
                                      encoding="utf-8")
    template = (Path(__file__).resolve().parents[1] / "docs/report-templates/rejection.html").read_text(encoding="utf-8")
    data = json.dumps(dict(summary=summary, bins=bins), separators=(",", ":"), allow_nan=False)
    (out / "rejection.html").write_text(template.replace("__DATA__", data), encoding="utf-8")


if __name__ == "__main__":
    main()
