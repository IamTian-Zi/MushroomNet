"""Reproduce the v0.4 memory experiments with the installed MushroomNet package."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, median

import numpy as np

import mushroomnet as mn
from mushroomnet.visual_homing import camera, home, learn_frames


RULES = {"binary": {}, "count": {"learning_rule": "count"},
         **{f"decay_{r:.2f}": {"learning_rule": "decay", "decay": r}
            for r in (.90, .95, .99)}}
PAIRS = [(0, 0), (1, 0), (99, 1), (50, 50), (1, 99)]


def share(evidence):
    total = sum(evidence)
    return float(evidence[0] / total) if total else None


def repeated():
    """Use the same start image and left-then-right order as signals.js."""
    x = camera(3, 0, math.pi / 2)
    for rule, options in RULES.items():
        model = mn.MushroomBody(adaptive_k=False, **options)
        for left, right in PAIRS:
            model.clear_memory()
            state = model.forward(x)
            for side, n in enumerate((left, right)):
                for _ in range(n):
                    state.learn(side)
            a, b = state.read_evidence()
            l, r = state.read()
            target = share([left, right])
            estimate = share([a, b])
            yield dict(rule=rule, left=left, right=right, left_evidence=a, right_evidence=b,
                       left_score=l, right_score=r, turn=r-l, target_left=target,
                       left_share=estimate, abs_error=None if target is None else abs(estimate-target))


def controlled_pair(options, common):
    """With one-to-one wiring exactly common of 20 active KCs are shared."""
    model = mn.MushroomBody(40, 40, 1, 20, wiring=np.arange(40)[:, None], adaptive_k=False, **options)
    a = np.zeros(40, dtype=np.float32)
    a[:20] = 1
    b = np.roll(a, 20-common)
    first, second = model.forward(a), model.forward(b)
    if len(np.intersect1d(first.active, second.active)) != common:
        raise RuntimeError("overlap mismatch")
    return first, second


def overlap():
    # Keep the pair size fixed, counterbalance which pattern was last.
    for rule, options in RULES.items():
        for common in (0, 5, 10, 15, 20):
            for ratio in (1, 4):
                for reverse in (False, True):
                    a, b = controlled_pair(options, common)
                    block = [0] * ratio + [1]
                    if reverse:
                        block.reverse()
                    for side in block * (100 // len(block)):
                        (a, b)[side].learn(side)
                    ea, eb = a.read_evidence(), b.read_evidence()
                    pa, pb = share(ea), share(eb)
                    yield dict(rule=rule, overlap=common/20, ratio=ratio, last=block[-1],
                               a_left=pa, b_left=pb, a_strength=sum(ea), b_strength=sum(eb),
                               a_error=1-pa, b_error=pb, mae=((1-pa)+pb)/2)


def shift():
    """Measure A retention and B adaptation, including a same-input label reversal."""
    for rule, options in RULES.items():
        for common in (10, 20):
            a, b = controlled_pair(options, common)
            for _ in range(100):
                a.learn(0)
            for step in range(121):
                if step:
                    b.learn(1)
                ea, eb = a.read_evidence(), b.read_evidence()
                yield dict(rule=rule, overlap=common/20, right_writes=step,
                           a_left=share(ea), b_right=1-share(eb),
                           a_left_evidence=ea[0], a_right_evidence=ea[1],
                           b_left_evidence=eb[0], b_right_evidence=eb[1])


class BinaryShare:
    """Control for the change in steering scale when using normalized scores."""
    def __init__(self, model):
        self.model = model

    def predict(self, x):
        scores = self.model.predict(x)
        total = scores.sum()
        return scores / total if total else scores


def homing():
    for rule, options in [*RULES.items(), ("binary_share", {})]:
        model = mn.MushroomBody(seed=123, adaptive_k=False, **options)
        list(learn_frames(model))
        controller_input = BinaryShare(model) if rule == "binary_share" else model
        for start in range(1, 13):
            for tangent in (-1, 1):
                t = home(controller_input, start, tangent, trained=True)
                yield dict(rule=rule, start=start, tangent=tangent, arrived=t.arrived,
                           steps=t.steps, final_distance=t.final_distance)
        if model.stats()["samples_seen"] != 192:
            raise RuntimeError("unexpected writes during homing")


def summarize(tables):
    result = {"version": mn.__version__, "seed": 123, "rules": RULES,
              "overlap_mae": {}, "shift": {}, "homing": {}}
    for rule in RULES:
        rows = [r for r in tables["overlap"] if r["rule"] == rule]
        result["overlap_mae"][rule] = {
            f"{ratio}:1": {f"{o:.0%}": mean(r["mae"] for r in rows
                                             if r["overlap"] == o and r["ratio"] == ratio)
                           for o in (0, .25, .5, .75, 1)} for ratio in (1, 4)}
        shifts = {}
        for o in (.5, 1):
            rows = [r for r in tables["shift"] if r["rule"] == rule and r["overlap"] == o]
            shifts[f"{o:.0%}"] = dict(
                first_right_majority=next((r["right_writes"] for r in rows if r["b_right"] > .5), None),
                old_left_after_20=rows[20]["a_left"], old_left_after_120=rows[120]["a_left"],
                new_right_after_20=rows[20]["b_right"], new_right_after_120=rows[120]["b_right"])
        result["shift"][rule] = shifts
    for rule in [*RULES, "binary_share"]:
        rows = [r for r in tables["homing"] if r["rule"] == rule]
        success = [r["steps"] for r in rows if r["arrived"]]
        result["homing"][rule] = dict(arrivals=len(success), trials=len(rows),
                                      median_success_steps=median(success) if success else None,
                                      mean_steps_including_timeouts=mean(r["steps"] for r in rows))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/v0.4"))
    args = parser.parse_args()
    tables = {fn.__name__: list(fn()) for fn in (repeated, overlap, shift, homing)}
    result = summarize(tables)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        with (args.output / f"{name}.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    (args.output / "summary.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    template = (Path(__file__).resolve().parents[1] / "docs/report-templates/comparison.html").read_text(encoding="utf-8")
    data = dict(summary=result, repeated=tables["repeated"],
                shift=[[r["rule"], r["overlap"], r["a_left"], r["b_right"]] for r in tables["shift"]])
    (args.output / "comparison.html").write_text(
        template.replace("__DATA__", json.dumps(data, allow_nan=False)), encoding="utf-8")
    print(json.dumps(result["homing"], indent=2))
    print(args.output.resolve())


if __name__ == "__main__":
    main()
