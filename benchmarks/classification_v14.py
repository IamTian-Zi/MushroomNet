"""v1.4 generic classification. Offline scikit-learn datasets, held-out calibration."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import platform

import numpy as np
import sklearn
from sklearn.datasets import load_digits, load_wine
from sklearn.model_selection import train_test_split

import mushroomnet as mn


def split(dataset, seed):
    x, y = (load_digits if dataset.startswith("digits") else load_wine)(return_X_y=True)
    classes = 8 if dataset.startswith("digits") else 2
    known = np.flatnonzero(y < classes)
    unknown = np.flatnonzero(y >= classes)

    def partition(rows, ratio):
        return train_test_split(rows, test_size=ratio, random_state=seed, stratify=y[rows])

    train, remaining = partition(known, .4)
    val, test = partition(remaining, .5)
    if dataset == "digits_shift":
        u_val, u_test = np.flatnonzero(y == 8), np.flatnonzero(y == 9)
    else:
        u_val, u_test = partition(unknown, .5)
    parts = (train, val, test, u_val, u_test)
    assert sorted(np.concatenate(parts)) == list(range(len(x)))
    if dataset.startswith("digits"):
        x = x / 16
    else:
        x = (x-x[train].mean(0))/x[train].std(0)
    return x.astype(np.float32), y, classes, parts


def evaluate(model, x, y, known, unknown):
    indices = np.concatenate([known, unknown])
    rows = x[indices]
    before = model.to_bytes()
    scores = model.predict_batch(rows)
    states = [model.forward(row) for row in rows]
    decisions = model.decide_batch(rows, threads=3)
    assert decisions == [s.decide() for s in states]
    assert decisions == model.decide_batch(rows, threads=1, simd=False)
    np.testing.assert_array_equal(scores, [s.output for s in states])
    labels = model.predict_labels(rows)
    assert labels.tolist() == [d.label for d in decisions]
    np.testing.assert_array_equal(model.predict_labels(rows, reject=False), scores.argmax(1))
    n = len(known)
    correct = int((labels[:n] == y[known]).sum())
    rejected = sum(d.unknown for d in decisions[:n])
    wrong = n-correct-rejected
    false = sum(not d.unknown for d in decisions[n:])
    top1 = int((scores[:n].argmax(1)==y[known]).sum())
    assert model.score(x[known], y[known]) == correct/n
    assert model.score(x[known], y[known], reject=False) == top1/n
    assert before == model.to_bytes()
    assert mn.MushroomBody.from_bytes(before).decide_batch(rows) == decisions
    return dict(known=n, unknown=len(unknown), top1=top1, correct=correct, rejected=rejected,
                wrong=wrong, false_accepts=false, labels=labels.tolist())


def run(dataset, seed, rule, decay, target):
    x,y,classes,parts = split(dataset, seed)
    train,val,test,u_val,u_test = parts
    model = mn.MushroomBody(x.shape[1],output_dim=classes,seed=seed,learning_rule=rule,decay=decay)
    other = mn.MushroomBody.from_bytes(model.to_bytes())
    model.fit(x[train],y[train])
    for chunk in np.array_split(train, 7):
        other.partial_fit(x[chunk],y[chunk])
    assert model.to_bytes() == other.to_bytes()
    old = asdict(model.policy)
    result = model.calibrate(x[val],y[val],unknown_data=x[u_val],target_fpr=target,apply=False)
    assert model.to_bytes() == other.to_bytes()
    report = other.calibrate(x[val],y[val],unknown_data=x[u_val],target_fpr=target,
                             threads=1,simd=False)
    assert report.policy == result.policy and report.fpr <= target
    assert model.to_bytes()[:-20] == other.to_bytes()[:-20]
    check = evaluate(other,x,y,val,u_val)
    assert (check["correct"],check["wrong"],check["false_accepts"]) == (
        report.correct,report.wrong,report.false_accepts)
    before = evaluate(model,x,y,test,u_test)
    after = evaluate(other,x,y,test,u_test)
    assert before["top1"] == after["top1"]
    return dict(dataset=dataset,seed=seed,rule=rule,decay=model.decay,train=len(train),
                initial_policy=old,validation=asdict(report),before=before,after=after)


def main(out, target):
    rows = []
    for dataset in ("digits","wine","digits_shift"):
        for seed in (123,456,789):
            for rule,decay in (("binary",None),("count",None),("decay",.95),("decay",.999)):
                r = run(dataset,seed,rule,decay,target)
                print(dataset,seed,rule,decay,r["after"]["correct"],flush=True)
                rows.append(r)
    out.mkdir(exist_ok=True,parents=True)
    metadata = dict(python=platform.python_version(),numpy=np.__version__,
                    sklearn=sklearn.__version__,mushroomnet=mn.__version__)
    name = "classification.json" if target == .05 else "classification_01.json"
    (out/name).write_text(json.dumps(dict(metadata=metadata,runs=rows),
                                                       separators=(",",":"))+"\n")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=Path("results/v1.4"))
    args = parser.parse_args()
    for target in (.05, .01):
        main(args.out, target)
