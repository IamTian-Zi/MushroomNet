"""Paired A -> B -> A, cold-start B, and deletion branches on fixed projections."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np
import mushroomnet as mn
from mushroomnet.visual_homing import LANDMARKS, training_stream
from .rejection import OFFSETS, layouts, views


SEEDS = (123, 456, 789)
MAP_SEED = 71001
VECTOR_SEED = 72001
VECTOR_COUNT = 32
PAIRS = 6
RULES = ("binary", "count", "decay")
MODES = ("cold", "online", "protected")
B_STEPS = (0, 12, 24, 48, 96, 144, 192)
RETURN_STEPS = (12, 48, 192)


def train_data(scene):
    return [(y, x) for _, _, y, x in training_stream(landmarks=scene)]


def probes(scene):
    return [(side, x) for _, side, _, x in views(scene, 0, OFFSETS)]


def observe(model, items):
    """Track correctness per view so that recovered mistakes cannot inflate retention."""
    raw, correct, accepted = [], [], []
    for y, x in items:
        state = model.forward(x)
        scores = state.output
        raw.append(scores[y] > scores[1-y])
        correct.append(state.label == y)
        accepted.append(not state.unknown)
    return np.array(raw), np.array(correct), np.array(accepted)


def checkpoint(model, tests, reference, phase, writes):
    stats = model.stats()
    row = dict(phase=phase, writes=writes, clock=stats["samples_seen"],
               group_bytes=stats["group_bytes"])
    for name, items in tests.items():
        raw, correct, accepted = observe(model, items)
        if name == "C":
            row["C_false_accept"] = int(accepted.sum())
            continue
        row[name+"_direction"] = int(raw.sum())
        row[name+"_correct"] = int(correct.sum())
        row[name+"_accepted"] = int(accepted.sum())
        if name == "A":
            row["A_original"] = int(reference.sum())
            row["A_retained"] = int((reference & correct).sum())
    return row


def write(model, frames, group):
    for y, x in frames:
        model.learn(x, y, group=group)


def branch(seed, rule, mode, a, b, tests):
    """Replay the identical prefix on a separate model for the forget-B branch."""
    model = mn.MushroomBody(seed=seed, learning_rule=rule)
    if mode != "cold":
        write(model, a, "A")
        if mode == "protected":
            model.consolidate("A")
    reference = observe(model, tests["A"])[1]
    rows = []
    for phase, frames, group, steps in (("B", b, "B", B_STEPS),
                                         ("return", a, "A", RETURN_STEPS)):
        previous = 0
        for n in steps:
            write(model, frames[previous:n], group)
            rows.append(checkpoint(model, tests, reference, phase, n))
            previous = n
        if mode == "cold":
            return rows
        if phase == "B":
            before_return = model.weights

    deletion = mn.MushroomBody(seed=seed, learning_rule=rule)
    write(deletion, a, "A")
    original = deletion.weights
    if mode == "protected":
        deletion.consolidate("A")
    write(deletion, b, "B")
    np.testing.assert_array_equal(deletion.weights, before_return)
    if deletion.forget("B") != len(b) or set(deletion.groups) != {"A"}:
        raise AssertionError("incomplete B removal")
    # No time travel: unprotected A still aged during all B writes.
    if rule == "decay" and mode != "protected":
        original *= deletion.decay ** len(b)
    np.testing.assert_allclose(deletion.weights, original, rtol=1e-12, atol=0)
    rows.append(checkpoint(deletion, tests, reference, "forget_B", 0))
    return rows


def aggregate(rows, n):
    result = {}
    by_stage = defaultdict(list)
    for r in rows:
        by_stage[r["phase"], r["writes"]].append(r)
    for (phase, writes), group in by_stage.items():
        reads = len(group) * n
        entry = dict(views=reads, mean_group_bytes=float(np.mean([r["group_bytes"] for r in group])))
        for field in ("A_direction", "A_correct", "A_accepted", "B_direction", "B_correct",
                      "B_accepted", "C_false_accept"):
            entry[field] = sum(r[field] for r in group) / reads
        total = sum(r["A_original"] for r in group)
        entry["A_retention"] = sum(r["A_retained"] for r in group) / total if total else None
        result[f"{phase}_{writes}"] = entry
    return result


def adaptation(stages):
    """Area under effective accuracy vs B writes, divided by the number of writes."""
    values = [stages[f"B_{n}"]["B_correct"] for n in B_STEPS]
    return sum((b-a) * (values[i]+values[i+1]) / 2
               for i, (a, b) in enumerate(zip(B_STEPS, B_STEPS[1:]))) / B_STEPS[-1]


def vector_control():
    """Independent labeled vectors: measure exact recall, not transfer to nearby poses."""
    rng = np.random.default_rng(VECTOR_SEED)
    rows = []
    for seed in SEEDS:
        a, b = [[(i % 2, rng.standard_normal(750)) for i in range(VECTOR_COUNT)]
                for _ in range(2)]
        for rule in RULES:
            for mode in ("online", "protected"):
                m = mn.MushroomBody(seed=seed, learning_rule=rule)
                write(m, a, "A")
                original = m.weights
                if mode == "protected":
                    m.consolidate("A")
                for phase in ("A_only", "A_B", "forget_B"):
                    if phase == "A_B":
                        write(m, b, "B")
                    if phase == "forget_B":
                        m.forget("B")
                        if rule == "decay" and mode == "online":
                            original *= m.decay**len(b)
                        np.testing.assert_allclose(m.weights, original, rtol=1e-12, atol=0)
                    row = dict(seed=seed, rule=rule, mode=mode, phase=phase)
                    for name, items in (("A", a), ("B", b)):
                        _, correct, accepted = observe(m, items)
                        row[name+"_correct"] = int(correct.sum())
                        row[name+"_accepted"] = int(accepted.sum())
                    rows.append(row)
    return rows


def vector_summary(rows):
    result = {}
    for phase in ("A_only", "A_B", "forget_B"):
        subset = [r for r in rows if r["phase"] == phase]
        result[phase] = {k: sum(r[k] for r in subset) / (len(subset)*VECTOR_COUNT)
                         for k in ("A_correct", "A_accepted", "B_correct", "B_accepted")}
    return result


def run():
    a = train_data(LANDMARKS)
    a_test = probes(LANDMARKS)
    scenes = dict(layouts(MAP_SEED, 2*PAIRS))
    rows = []
    for pair in range(PAIRS):
        b = train_data(scenes[pair])
        tests = {"A": a_test, "B": probes(scenes[pair]), "C": probes(scenes[pair+PAIRS])}
        for seed in SEEDS:
            for rule in RULES:
                for mode in MODES:
                    prefix = dict(pair=pair, seed=seed, rule=rule, mode=mode)
                    rows.extend({**prefix, **r} for r in branch(seed, rule, mode, a, b, tests))
        print(f"Finished pair {pair+1}/{PAIRS}", flush=True)
    return rows, len(a_test)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/v0.7"))
    out = parser.parse_args().output
    rows, n = run()
    vectors = vector_control()
    summary = dict(version=mn.__version__, seeds=SEEDS, map_seed=MAP_SEED, pairs=PAIRS,
                   offsets=OFFSETS, views_per_map=n, b_steps=B_STEPS, return_steps=RETURN_STEPS,
                   decay=0.95, vector_seed=VECTOR_SEED, vectors_per_group=VECTOR_COUNT,
                   rules={}, adaptation={}, vector_control={})
    for rule in RULES:
        summary["rules"][rule] = {}
        summary["adaptation"][rule] = {}
        summary["vector_control"][rule] = {}
        for mode in MODES:
            selected = [r for r in rows if r["rule"] == rule and r["mode"] == mode]
            stages = aggregate(selected, n)
            summary["rules"][rule][mode] = stages
            summary["adaptation"][rule][mode] = adaptation(stages)
            if mode != "cold":
                subset = [v for v in vectors if v["rule"] == rule and v["mode"] == mode]
                summary["vector_control"][rule][mode] = vector_summary(subset)
    out.mkdir(parents=True, exist_ok=True)
    for filename, records in (("runs.csv", rows), ("vectors.csv", vectors)):
        with (out / filename).open("w", newline="", encoding="utf-8") as fp:
            writer = csv.DictWriter(fp, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n",
                                      encoding="utf-8")
    template = (Path(__file__).resolve().parents[1] / "docs/report-templates/continual.html").read_text(encoding="utf-8")
    data = json.dumps(summary, separators=(",", ":"), allow_nan=False)
    (out / "continual.html").write_text(template.replace("__DATA__", data), encoding="utf-8")


if __name__ == "__main__":
    main()
