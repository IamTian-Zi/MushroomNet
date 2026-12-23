"""v0.9 held-out classification, checkpoint continuation and tensor parity."""

import argparse
import csv
import io
import json
from pathlib import Path
import statistics
from tempfile import TemporaryDirectory

import numpy as np
import sklearn
from sklearn.datasets import load_digits, load_wine
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn

import mushroomnet as mn
from mushroomnet.torch import MushroomLayer


SEEDS = (123, 456, 789)
RULES = {"binary": {}, "count": {"learning_rule": "count"},
         "decay95": {"learning_rule": "decay", "decay": .95},
         "decay999": {"learning_rule": "decay", "decay": .999}}
BATCHES = (1, 3, 4, 17, 64, 256, 360)


def dataset(name, seed):
    data = load_digits() if name == "digits" else load_wine()
    y = data.target.astype(np.int64)
    train, test = train_test_split(np.arange(len(y)), test_size=.2,
                                   stratify=y, random_state=seed)
    if name == "digits":
        x = data.images.astype(np.float32) / 16
    else:
        x = StandardScaler().fit(data.data[train]).transform(data.data).astype(np.float32)
    return x[train], y[train], x[test], y[test], test


def flat(x):
    return x.reshape(len(x), -1)


def predict(model, x, **options):
    fn = model.predict_images if x.ndim == 3 else model.predict_batch
    return fn(x, **options)


def train_and_check(x, y, test, seed, rule, path):
    config = dict(input_dim=flat(x).shape[1], output_dim=int(y.max())+1,
                  seed=seed, **RULES[rule])
    model = mn.MushroomBody(**config)
    pivot = len(x)//2
    before = []
    for i, (row, label) in enumerate(zip(flat(x), y)):
        state = model.forward(row)
        before.append(state.output)
        state.learn(label)
        if i+1 == pivot:
            model.save(path)
            resumed = mn.load(path)
            np.testing.assert_array_equal(predict(resumed, test), predict(model, test))
    resumed.fit(x[pivot:], y[pivot:])
    if resumed.to_bytes() != model.to_bytes():
        raise AssertionError("continuation differs from uninterrupted training")
    states = [model.forward(row) for row in flat(test)]
    scores = np.stack([s.output for s in states])
    labels = np.array([-1 if s.unknown else s.label for s in states])
    model.save(path)
    restored = mn.load(path)
    if restored.to_bytes() != model.to_bytes():
        raise AssertionError("checkpoint did not round-trip")
    np.testing.assert_array_equal(predict(restored, test), scores)
    # Compare the same training order through batches of tensors. A single
    # frozen inference before training cannot see earlier writes in that batch.
    layer = MushroomLayer(mn.MushroomBody(**config))
    n = min(len(x), 64)
    frozen = predict(layer.memory, x[:n])
    online = []
    for i in range(0, len(y), 64):
        part = layer.learn_batch(torch.from_numpy(x[i:i+64]), torch.from_numpy(y[i:i+64]))
        online.append(part.numpy())
    np.testing.assert_array_equal(np.concatenate(online), np.stack(before))
    if layer.memory.to_bytes() != model.to_bytes():
        raise AssertionError("online updates changed across chunk boundaries")
    different = int(np.any(frozen != np.stack(before[:n]), axis=1).sum())
    tensor = torch.from_numpy(test)
    if test.ndim == 3:
        tensor = tensor.unsqueeze(1)
    np.testing.assert_array_equal(layer(tensor).numpy(), scores)
    buffer = io.BytesIO()
    torch.save(layer.state_dict(), buffer)
    buffer.seek(0)
    clone = MushroomLayer(mn.MushroomBody(**config))
    clone.load_state_dict(torch.load(buffer, weights_only=True))
    np.testing.assert_array_equal(clone(tensor).numpy(), scores)
    checks = []
    if x.ndim == 3:
        for size in BATCHES:
            for threads, simd in ((1, False), (1, True), (4, True), (0, True)):
                actual = np.concatenate([model.predict_images(test[i:i+size], threads=threads, simd=simd)
                                         for i in range(0, len(test), size)])
                np.testing.assert_array_equal(actual, scores)
                checks.append(dict(seed=seed, method=rule, batch=size, threads=threads, simd=simd,
                                   rows=len(test), max_abs_error=float(np.max(np.abs(actual-scores)))))
    sizes = dict(checkpoint_bytes=path.stat().st_size, frozen_vs_online_different=different,
                 first_batch=n, train=len(y), test=len(test))
    return scores, labels, sizes, checks


def torch_features(x, y, test, seed):
    """Train a small classifier on train only. Reuse its frozen penultimate features."""
    torch.manual_seed(seed)
    encoder = nn.Sequential(nn.Flatten(), nn.Linear(flat(x).shape[1], 64), nn.ReLU())
    net = nn.Sequential(encoder, nn.Linear(64, int(y.max())+1))
    optimizer = torch.optim.Adam(net.parameters(), lr=.01)
    inputs, targets, query = map(torch.from_numpy, (x, y, test))
    for _ in range(30):
        for idx in torch.randperm(len(y)).split(64):
            optimizer.zero_grad()
            nn.functional.cross_entropy(net(inputs[idx]), targets[idx]).backward()
            optimizer.step()
    net.eval()
    encoder.requires_grad_(False)
    with torch.no_grad():
        features = encoder(inputs)
        head = MushroomLayer(mn.MushroomBody(64, output_dim=int(y.max())+1, seed=seed,
                                            learning_rule="count"))
        head.fit(features, targets)
        hybrid = nn.Sequential(encoder, head)
        scores = hybrid(query)
        np.testing.assert_array_equal(scores.numpy(),
                                      head.memory.predict_batch(encoder(query).numpy()))
        return net(query).numpy(), scores.numpy()


def summarize(rows):
    summary = {}
    for r in rows:
        by_method = summary.setdefault(r["dataset"], {})
        if r["method"] in by_method:
            continue
        subset = [v for v in rows if (v["dataset"], v["method"]) == (r["dataset"], r["method"])]
        acc = [v["accuracy"] for v in subset]
        metrics = {k: statistics.mean(v[k] for v in subset)
                   for k in ("accuracy", "strict_accuracy", "tie_rate", "coverage",
                             "effective_accuracy") if r[k] is not None}
        metrics.update(min_accuracy=min(acc), max_accuracy=max(acc))
        by_method[r["method"]] = metrics
    return summary


def report(out, data, raw):
    # Embed the original held-out pixels and per-model decisions, not the training set.
    digits = load_digits().images
    examples = {}
    for r in raw:
        if r["dataset"] != "digits" or r["seed"] != SEEDS[0]:
            continue
        idx = r["index"]
        if idx not in examples:
            examples[idx] = dict(index=idx, target=r["target"], pixels=digits[idx].astype(int).tolist(),
                                 methods={})
        examples[idx]["methods"][r["method"]] = [r["predicted"], r["tied"], r["selective"]]
    template = (Path(__file__).resolve().parents[1] / "docs/report-templates/classification.html").read_text(encoding="utf-8")
    payload = json.dumps(dict(summary=data, examples=list(examples.values())), separators=(",", ":"))
    (out / "classification.html").write_text(template.replace("__DATA__", payload), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/v0.9"))
    out = parser.parse_args().output
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    rows, raw, batches, checkpoints = [], [], [], []
    for name in ("digits", "wine"):
        for seed in SEEDS:
            x, y, test, truth, ids = dataset(name, seed)

            def record(method, scores, labels=None):
                winner = scores.argmax(axis=1)
                tied = (scores == scores.max(axis=1, keepdims=True)).sum(axis=1) > 1
                hit = winner == truth
                rows.append(dict(dataset=name, seed=seed, method=method, train=len(y), test=len(truth),
                                 accuracy=float(hit.mean()), strict_accuracy=float((hit & ~tied).mean()),
                                 tie_rate=float(tied.mean()),
                                 coverage=None if labels is None else float((labels >= 0).mean()),
                                 effective_accuracy=None if labels is None else float((labels == truth).mean())))
                for i, idx in enumerate(ids):
                    raw.append(dict(dataset=name, seed=seed, method=method, index=int(idx),
                                    target=int(truth[i]), predicted=int(winner[i]), tied=bool(tied[i]),
                                    selective=None if labels is None else int(labels[i])))

            for method, model in (("1nn", KNeighborsClassifier(n_neighbors=1)),
                                  ("logistic", LogisticRegression(max_iter=1000))):
                record(method, model.fit(flat(x), y).predict_proba(flat(test)))
            with TemporaryDirectory(dir=out) as tmp:
                for rule in RULES:
                    path = Path(tmp) / "memory.mnet"
                    scores, labels, sizes, checks = train_and_check(x, y, test, seed, rule, path)
                    record(rule, scores, labels)
                    batches.extend(checks)
                    checkpoints.append(dict(dataset=name, seed=seed, method=rule, **sizes))
                    if name == "digits" and seed == SEEDS[0] and rule == "count":
                        (out / "digits_count.mnet").write_bytes(path.read_bytes())
            mlp, hybrid = torch_features(x, y, test, seed)
            record("torch_mlp", mlp)
            record("torch_count", hybrid)
            print(name, seed, " ".join(f'{r["method"]}={r["accuracy"]:.2%}' for r in rows[-8:]),
                  flush=True)
    for filename, records in (("runs", rows), ("predictions", raw), ("batch", batches),
                              ("checkpoints", checkpoints)):
        with (out / f"{filename}.csv").open("w", encoding="utf-8", newline="") as fp:
            writer = csv.DictWriter(fp, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    data = dict(version=mn.__version__, torch=torch.__version__, sklearn=sklearn.__version__,
                numpy=np.__version__, device="cpu", seeds=SEEDS, batches=BATCHES,
                batch_cases=len(batches), batch_rows=sum(r["rows"] for r in batches),
                max_abs_error=max(r["max_abs_error"] for r in batches),
                checkpoint_cases=len(checkpoints), results=summarize(rows))
    (out / "summary.json").write_text(json.dumps(data, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    report(out, data, raw)


if __name__ == "__main__":
    main()
