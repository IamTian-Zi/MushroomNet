"""Validate a paired 0.9.2/0.9.3 run and render an offline report."""
import json
from itertools import product
from math import isclose, isfinite
from pathlib import Path
from statistics import median

if __package__:
    from .archive import report_template
else:
    from archive import report_template


def checked(path):
    result = json.loads(path.read_text(encoding="utf8"))
    rows = result["rows"]
    if (result["baseline"], result["version"]) != ("0.9.2", "0.9.3") or not result["gpu"]:
        raise ValueError("wrong release pair or missing GPU")
    rules = ("binary", "count", "decay")
    modes = ("standard", "replay", "balanced", "hard", "novelty", "adaptive")
    sizes = (5000,10000,100000,1000000)
    datasets = ("synthetic","MNIST","FashionMNIST","CIFAR10")
    expected = set(product(("predict",),sizes,rules,(1,16,64,256,1024)))
    expected.update(product(("online",),sizes,rules,(64,)))
    expected.update(product(("trainer",),datasets,rules,modes))
    for row in rows:
        trainer = row["kind"] == "trainer"
        key = (row["kind"],row["dataset"] if trainer else row["kc"],row["rule"],
               row["mode"] if trainer else row["batch"])
        if key not in expected:
            raise ValueError(f"duplicate or unknown pair: {key}")
        expected.remove(key)
        trials = row["trials_ms"]
        if len(trials)!=2 or any(len(t)!=result["repeats"] or not all(isfinite(v) and v>0 for v in t)
                                 for t in trials):
            raise ValueError(f"invalid measurements: {key}")
        a,b = map(median,trials)
        if (a != row["old_ms"] or b != row["new_ms"] or not isclose(a/b,row["speedup"])
                or row["labels_changed"] or not 0 <= row["max_abs"] <= 1.01e-12
                or (row["kind"]!="predict" and not row["same_training"])
                or (trainer and not row["same_history"])):
            raise ValueError(f"timing or parity failure: {key}")
    if expected:
        raise ValueError(f"missing {len(expected)} pairs")
    return result


def main():
    folder = Path("results/v0.9.3")
    result = checked(folder/"parallel.json")
    series = json.loads((folder/"concurrency.json").read_text(encoding="utf8"))
    if [r["kc"] for r in series] != [5000,10000,100000,1000000]:
        raise ValueError("missing concurrency rows")
    for r in series:
        if (r["batch"]!=256 or not r["exact"] or len(r["trials_ms"])!=3
                or r["rows_per_chunk"] != [1, 4, min(256, 4000000//max(784, ((r["kc"]+1023)//1024)*50))]
                or any(len(t)!=3 or min(t)<=0 for t in r["trials_ms"])
                or r["median_ms"]!=list(map(median,r["trials_ms"]))):
            raise ValueError(r)
    result["concurrency"]=series
    template = report_template("parallel")
    raw = json.dumps(result, allow_nan=False).replace("<","\\u003c")
    (folder/"parallel.html").write_text(template.replace("__PAIRED__", raw), encoding="utf8")
    for label in ("predict", "online", "trainer"):
        speeds = [r["speedup"] for r in result["rows"] if r["kind"]==label]
        print(label,len(speeds),sum(v>1 for v in speeds),min(speeds),median(speeds),max(speeds))


if __name__ == "__main__":
    main()
