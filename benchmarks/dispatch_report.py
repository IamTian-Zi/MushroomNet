"""Check all v0.9.5 paired measurements before creating an offline report."""
from itertools import product
import json
from math import isfinite, isclose
from pathlib import Path
import re
from statistics import median

from .dispatch import DIGEST, REPEATS, ROOT, SIZES, SOURCES


def checked(path):
    run = json.loads(path.read_text(encoding="utf8"))
    if ((run["baseline"],run["version"],run["repeats"])!=("0.9.4","0.9.5", REPEATS)
            or run["baseline_sha256"]!=DIGEST or not run["gpu"]):
        raise ValueError("unexpected baseline or GPU environment")
    if set(run["inputs"])!=set(SOURCES) or not all(
            re.fullmatch("[0-9a-f]{64}",h) for h in run["inputs"].values()):
        raise ValueError("missing input digests")
    expected = set(product(["predict"], SOURCES, [5000,100000,1000000], ["count"], SIZES, ["auto"]))
    expected.update(product(["learn"], SOURCES, [1000000], ["count"], SIZES, ["auto"]))
    expected.update(product(["manual"], SOURCES, [1000000], ["count"], [256], ["radix","filter"]))
    expected.update(product(["predict","learn"], ["MNIST","FashionMNIST"], [1000000],
                            ["binary","decay"], [64,256], ["auto"]))
    routes = {}
    for row in run["rows"]:
        key = tuple(row[k] for k in ("task","source","kc","rule","batch","policy"))
        if key not in expected:
            raise ValueError(f"duplicate or unexpected measurement {key}")
        expected.remove(key)
        task,name,n,rule,size,policy = key
        trials = row["trials_ms"]
        if (len(trials)!=2 or any(len(t)!=REPEATS or
                any(not isfinite(v) or v<=0 for v in t) for t in trials)):
            raise ValueError(f"invalid trials {key}")
        a,b = map(median,trials)
        if (a!=row["old_ms"] or b!=row["new_ms"] or not isclose(a/b,row["speedup"])
                or not row["exact"] or row["values"]!=size*10
                or (task=="learn" and not row["snapshot"])
                or (task!="learn" and row["candidate_ids"]!=size*50)):
            raise ValueError(f"timing or parity failure {key}")
        route = row["route"]
        if route not in ("filter","radix","mixed"):
            raise ValueError(f"unknown route {key}")
        if policy!="auto":
            if route!=policy:
                raise ValueError(f"forced route ignored {key}")
            continue
        if routes.setdefault((name,n,size),route)!=route:
            raise ValueError(f"inconsistent route {key}")
        if (n*size<131072 or name in ("binary","zero","sparse","four")) and route!="radix":
            raise ValueError(f"expected radix {key}")
        if name=="mixed" and size>1 and n*size>=131072 and route!="mixed":
            raise ValueError(f"expected mixed {key}")
    if expected:
        raise ValueError(f"incomplete measurements, missing {len(expected)}")
    return run


def main():
    folder = ROOT/"results/v0.9.5"
    run = checked(folder/"dispatch.json")
    template = (Path(__file__).resolve().parents[1] / "docs/report-templates/dispatch_report.html").read_text(encoding="utf8")
    raw = json.dumps(run,allow_nan=False,separators=(",",":")).replace("<","\\u003c")
    (folder/"dispatch.html").write_text(template.replace("__RESULTS__",raw),encoding="utf8")
    for task in ("predict","learn","manual"):
        rows = [r for r in run["rows"] if r["task"]==task]
        speeds = [r["speedup"] for r in rows]
        print(task,len(rows),sum(s>1 for s in speeds),min(speeds),median(speeds),max(speeds),
              sum(r["batch"] for r in rows),sum(r.get("candidate_ids",0) for r in rows))


if __name__=="__main__":
    main()
