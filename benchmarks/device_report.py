"""Check completeness before rendering a standalone report from paired measurements."""
from itertools import product
import json
import math
from pathlib import Path

if __package__:
    from .archive import report_template
else:
    from archive import report_template


def load(folder):
    data = json.loads((folder/"device.json").read_text(encoding="utf8"))
    data["scale"] = json.loads((folder/"scale.json").read_text(encoding="utf8"))
    if data["errors"] or not data["gpu"]:
        raise ValueError("expected a complete CUDA run")
    rules = ("binary", "count", "decay")
    sizes = (5000, 10000, 100000, 1000000)
    modes = ("standard", "replay", "balanced", "hard", "novelty", "adaptive")
    tasks = ("synthetic", "MNIST", "FashionMNIST", "CIFAR10")
    for key in ("inference", "training", "scale"):
        rows = data[key]
        if key == "training":
            wanted = set(product(tasks, rules, modes))
            actual = {(r["dataset"], r["rule"], r["mode"]) for r in rows}
        else:
            wanted = set(product(sizes, rules, (64,) if key == "scale" else (1,16,64,256,1024)))
            actual = {(r["kc"], r["rule"], r["batch"]) for r in rows}
        if actual != wanted or len(rows) != len(wanted):
            raise ValueError(f"incomplete {key}")
        for row in rows:
            if not row["scores_ok"] or row["label_changes"] or not math.isfinite(row["max_abs"]):
                raise ValueError(row)
            if key != "inference" and not row["same_training"]:
                raise ValueError(row)
            if key == "training" and (not row["round_trip"] or row["cpu_accuracy"] != row["cuda_accuracy"]):
                raise ValueError(row)
            if any(not math.isfinite(v) or v <= 0 for k,v in row.items() if k.endswith("_ms")):
                raise ValueError(row)
    return data


def main():
    folder = Path("results/v0.9.2")
    data = load(folder)
    template = report_template("device")
    html = template.replace("__MEASUREMENTS__", json.dumps(data, allow_nan=False).replace("<", "\\u003c"))
    (folder/"device.html").write_text(html, encoding="utf8")
    print(data["gpu"], "complete", max(r["max_abs"] for name in ("training", "scale", "inference")
                                       for r in data[name]))


if __name__ == "__main__":
    main()
