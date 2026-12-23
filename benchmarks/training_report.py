"""Validate complete paired trial data and generate a self-contained report."""
from itertools import product
import json
from math import isfinite, isclose
from pathlib import Path
from statistics import median

if __package__:
    from .archive import report_template
else:
    from archive import report_template


def checked(path):
    data = json.loads(path.read_text(encoding="utf8"))
    if ((data["baseline"], data["version"], data["repeats"]) != ("0.9.3", "0.9.4", 6)
            or not data["gpu"]
            or data["digest"] != "bb90791e9cd25b7ffa4922cfc3a6cf58e9ad3f28654600179e0635429a5168d7"):
        raise ValueError("invalid baseline or environment")
    sizes = (5000, 10000, 100000, 1000000)
    rules = ("binary", "count", "decay")
    modes = ("standard", "replay", "balanced", "hard", "novelty", "adaptive")
    datasets = ("synthetic", "MNIST", "FashionMNIST", "CIFAR10")
    expected = set(product(("online",), sizes, rules, (64, 256, 1024)))
    expected.update(product(("trainer",), datasets, rules, modes))
    expected.update(product(("projection",), sizes, ("count",), (1024,)))
    expected.update(product(("overlap",), sizes, ("count",), (8, 32)))
    for r in data["rows"]:
        kind = r["kind"]
        key = (kind, r.get("dataset", r["kc"]), r["rule"],
               r.get("mode", r.get("limit", r.get("batch"))))
        if key not in expected:
            raise ValueError(f"duplicate or unexpected trial {key}")
        expected.remove(key)
        times = r["trials_ms"]
        if len(times)!=2 or any(len(t)!=6 or any(v<=0 or not isfinite(v) for v in t) for t in times):
            raise ValueError(f"invalid measurements {key}")
        a, b = map(median, times)
        if (a!=r["old_ms"] or b!=r["new_ms"] or not isclose(a/b,r["speedup"])):
            raise ValueError(f"invalid summary {key}")
        if kind == "projection":
            valid = r["exact"] and r["ids"] == 51200
        else:
            rows = r.get("batch")
            if kind == "trainer":
                rows = 64 if r["dataset"]=="synthetic" else 256
                train = 192 if r["dataset"]=="synthetic" else 512
                if r["kc"]!=5000 or not r["same_history"] or r["writes"] != (
                        train if r["mode"]=="standard" else train*5//4):
                    raise ValueError(f"invalid history {key}")
            if kind=="overlap" and rows!=1024:
                raise ValueError("invalid pipeline size")
            valid = (r["same_training"] and r["labels_changed"]==0 and r["rows"]==rows and
                     0 <= r["max_abs"] <= 1.01e-12 and (kind=="trainer" or r["exact"]))
        if not valid:
            raise ValueError(f"parity failure {key}")
    if expected:
        raise ValueError(f"missing {len(expected)} comparisons")
    return data


def main():
    folder = Path("results/v0.9.4")
    data = checked(folder/"training.json")
    template = report_template("training")
    raw = json.dumps(data,allow_nan=False).replace("<","\\u003c")
    (folder/"training.html").write_text(template.replace("__DATA__",raw),encoding="utf8")
    for kind in ("online","trainer","projection","overlap"):
        rows = [r for r in data["rows"] if r["kind"]==kind]
        speeds = [r["speedup"] for r in rows]
        print(kind,len(rows),sum(v>1 for v in speeds),min(speeds),median(speeds),max(speeds))


if __name__ == "__main__":
    main()
