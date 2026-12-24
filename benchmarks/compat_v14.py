"""Run each installed package in its own interpreter and compare actual snapshots."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np


def digest(x):
    return hashlib.sha256(x).hexdigest()


def exercise(folder, package, current):
    sys.path.insert(0,str(package.resolve()))
    import mushroomnet as mn
    assert Path(mn.__file__).resolve().is_relative_to(package.resolve())
    records = []
    rng = np.random.default_rng(974)
    x = rng.normal(size=(128,16)).astype(np.float32)
    y = rng.integers(0,3,size=len(x))
    for rule in ("binary","count","decay"):
        m = mn.MushroomBody(16,512,6,24,3,learning_rule=rule,seed=29)
        m.fit(x[:32],y[:32],group="base")
        if current:
            m.calibrate(x[32:64],y[32:64],unknown_data=x[64:96],target_fpr=.05)
        (folder/f"{mn.__version__}-{rule}.mnet").write_bytes(m.to_bytes())
    if not current:
        own_only = [*folder.glob(f"{mn.__version__}-*.mnet"), *folder.glob("1.4.0-*.mnet")]
    else:
        own_only = list(folder.glob("*.mnet"))
    for path in sorted(own_only):
        m = mn.load(path)
        assert m.to_bytes()==path.read_bytes()
        scores = m.predict_batch(x,threads=2)
        decisions = [m.forward(row).decide() for row in x]
        if current:
            assert decisions==m.decide_batch(x)
            assert m.predict_labels(x).tolist()==[r.label for r in decisions]
        updates = m.learn_batch(x[96:],y[96:],group="extra")
        records.append(dict(file=path.name,initial=digest(path.read_bytes()),
            scores=digest(scores.tobytes()),decisions=digest(json.dumps(
                [asdict(d) for d in decisions],sort_keys=True).encode()),
            updates=digest(updates.tobytes()),continued=digest(m.to_bytes())))
    print(json.dumps(dict(version=mn.__version__,records=records)))


def check(current, older, out):
    with TemporaryDirectory() as tmp:
        def run(package, mode):
            cmd=[sys.executable,"-I",str(Path(__file__).resolve()),"--child",tmp,
                 str(package.resolve()),mode]
            return json.loads(subprocess.check_output(cmd,text=True))
        assert run(current,"new")["version"]=="1.4.0"
        older_runs = [run(old,"old") for old in older]
        current_run = run(current,"new")
        lookup = {r["file"]:r for r in current_run["records"]}
        for run_info in older_runs:
            assert len(run_info["records"]) == 6
            for item in run_info["records"]:
                assert lookup[item["file"]] == item, (run_info["version"],item)
            print(run_info["version"],"6 snapshots x 128 queries + 32 updates verified")
        out.write_text(json.dumps(dict(old=older_runs,current=current_run),indent=2)+"\n")


if __name__=="__main__":
    if sys.argv[1:2]==["--child"]:
        exercise(Path(sys.argv[2]),Path(sys.argv[3]),sys.argv[4]=="new")
    else:
        parser=argparse.ArgumentParser(description=__doc__)
        parser.add_argument("current",type=Path)
        parser.add_argument("older",type=Path,nargs="+")
        parser.add_argument("--out",type=Path,default=Path("results/v1.4/compatibility.json"))
        args=parser.parse_args()
        check(args.current,args.older,args.out)
