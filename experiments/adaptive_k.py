"""Compare adaptive selection with the original K and a similar average write budget."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import numpy as np

from mushroomnet import MushroomBody
from mushroomnet.visual_homing import home, learn_frames, training_stream

if __package__:
    from .capacity import CONFIG, STARTS, at_start, novel_maps
else:
    from capacity import CONFIG, STARTS, at_start, novel_maps


MODES = {"fixed_50": dict(adaptive_k=False, top_k=50),
         "adaptive": dict(adaptive_k=True, min_k=25, top_k=50),
         "fixed_32": dict(adaptive_k=False, top_k=32)}


def run_one(cfg, mode, seed):
    options = dict(seed=seed, kc_dim=5000, **MODES[mode])
    model = MushroomBody(**options)
    frames = list(learn_frames(model))
    stats = model.stats()
    scores = [float(max(a, b)) for _, _, _, a, b in novel_maps(model, cfg)]
    routes = [home(model, i, s, trained=True) for i, s in STARTS]
    row = dict(mode=mode, seed=seed, min_write=min(f.k for f in frames),
               max_write=max(f.k for f in frames), mean_write=stats["mean_write_k"],
               saturation=mean(stats["saturation"]), novel_map_score=mean(scores),
               novel_map_false=mean(v >= cfg["false_threshold"] for v in scores),
               arrivals=sum(t.arrived for t in routes), mean_steps=mean(t.steps for t in routes))

    # Query after training: a state saved before training would freeze its original K.
    model.clear_memory()
    rng = np.random.default_rng(cfg["features_seed"])
    probes = rng.standard_normal((cfg["novel_vectors"], 750), dtype=np.float32)
    for _ in range(100):
        model.learn(rng.standard_normal(750, dtype=np.float32), 0)
    row["random_saturation_100"] = model.stats()["saturation"][0]
    row["random_novel_100"] = mean(float(model.predict(x)[0]) for x in probes)

    counts = MushroomBody(learning_rule="count", **options)
    wins = 0
    for majority in (0, 1):
        counts.clear_memory()
        for _, _, side, x in training_stream():
            for _ in range(cfg["count_ratio"] if side == majority else 1):
                counts.learn(x, side)
        for i, s in STARTS:
            if int(s > 0) != majority:
                left, right = counts.predict(at_start(i, s))
                wins += int(s * (right - left) > 0)
    row["rare_correct"] = wins
    return row, routes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/v0.5.1"))
    output = parser.parse_args().output
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    rows, trials = [], []
    for mode in MODES:
        for seed in cfg["seeds"]:
            row, routes = run_one(cfg, mode, seed)
            rows.append(row)
            trials.extend(dict(mode=mode, seed=seed, start=t.start, tangent=t.tangent,
                               steps=t.steps, arrived=t.arrived, final_distance=t.final_distance)
                          for t in routes)
    summary = {}
    for mode in MODES:
        group = [row for row in rows if row["mode"] == mode]
        summary[mode] = {}
        for name in group[0]:
            if name not in ("mode", "seed"):
                reduce = {"arrivals": sum, "rare_correct": sum, "min_write": min,
                          "max_write": max}.get(name, mean)
                summary[mode][name] = reduce(row[name] for row in group)
    output.mkdir(parents=True, exist_ok=True)
    for name, records in (("runs", rows), ("trials", trials)):
        with (output / f"{name}.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=records[0])
            writer.writeheader()
            writer.writerows(records)
    result = dict(seeds=cfg["seeds"], modes=MODES, trials_per_mode=len(cfg["seeds"])*len(STARTS),
                  results=summary)
    text = json.dumps(result, indent=2, allow_nan=False)
    (output / "summary.json").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
