"""Matched-duration clock comparison and separate calibration for selective learning."""
import argparse
from itertools import product
import json
import math
from pathlib import Path
import platform

import numpy as np
import mushroomnet as mn
from mushroomnet.stream import FrameProcessor, KeyframePolicy
from keyframes_v13 import training, view, LANDMARKS

FPS = (30, 60, 120)
MODES = ("writes", "frames", "time")
# At 60 Hz with one write per frame all three have the same physical half-life.
RATES = {"writes": .95, "frames": .95, "time": .95**60}
SEEDS = {"validation": (101, 202, 303), "test": (123, 456, 789)}
HALF_LIVES = (.25, .5, 1., 2., 4., 8., 16.)
TARGET = .05


def probes(split):
    rng = np.random.default_rng(13101 if split == "validation" else 13102)
    phase = .5 if split == "validation" else 0
    radii = np.hypot(*LANDMARKS[:, :2].T)
    images, labels = [], []
    for n in range(13):
        scene = LANDMARKS.copy()
        if n:
            angles = rng.uniform(0, math.tau, len(scene))
            scene[:, 0], scene[:, 1] = radii*np.cos(angles), radii*np.sin(angles)
        for i, side, yaw in product(range(12), (0,1), (-10,0,10)):
            images.append(view(3., math.tau*(i+phase)/12, side, yaw, scene))
            labels.append(side if n == 0 else -1)
    return np.stack(images), np.array(labels)


def fit(data, mode, fps, dedup, seed, retention, policy=None, verify=False):
    x, y = (a[::120//fps] for a in data)
    assert len(x) == 16*fps
    m = mn.MushroomBody(seed=seed, learning_rule="decay", decay=retention,
                        decay_mode=mode, policy=policy)
    p = FrameProcessor(m, transform=lambda z: z, keyframes=KeyframePolicy() if dedup else None)
    if verify:
        ref = mn.MushroomBody.from_bytes(m.to_bytes())
    previous = 0
    for i,(row, label) in enumerate(zip(x, y)):
        stamp = round(i*1e9/fps)
        r = p.process(row, timestamp_ns=stamp, label=label)
        if verify:
            if mode == "frames":
                ref.advance_decay(frames=1)
            if mode == "time":
                ref.advance_decay(seconds=(stamp-previous)/1e9)
            if r.write_reason == "written":
                ref.learn(row, int(label))
            if i == len(x)//2:
                ref = mn.MushroomBody.from_bytes(ref.to_bytes())
        previous = stamp
    if verify:
        assert ref.to_bytes() == m.to_bytes()
    return m,p,previous


def observe(m, test, verify=False):
    x,y = test
    states = [m.forward(row) for row in x]
    scores = np.stack([s.output for s in states])
    if verify:
        clone = mn.MushroomBody.from_bytes(m.to_bytes())
        np.testing.assert_array_equal(scores, clone.predict_batch(x, threads=1, simd=False))
        np.testing.assert_array_equal(scores, m.predict_batch(x, threads=3))
        assert m.to_bytes() == clone.to_bytes()
    familiar = np.array([s.coverage.max() for s in states])
    confidence = np.array([s.confidence for s in states])
    correct = (scores.argmax(axis=1) == y) & (scores[:,0] != scores[:,1])
    accepted = np.array([not s.unknown for s in states])
    eligible = scores[:,0] != scores[:,1]
    return dict(familiar=familiar, confidence=confidence, correct=correct,
                accepted=accepted, known=y >= 0, eligible=eligible)


def metrics(obs):
    k = obs["known"]
    ok, acc = obs["correct"], obs["accepted"]
    return dict(accuracy=ok[k].mean(), accepted_correct=(ok & acc)[k].mean(),
                reject=1-acc[k].mean(), false_accept=acc[~k].mean(),
                familiarity=obs["familiar"][k].mean(), novel_familiarity=obs["familiar"][~k].mean())


def calibrate(data, mode="time"):
    # Freeze a single pair across all frame rates. Prefer correct accepted directions,
    # subject to a false-accept ceiling on each validation frame rate.
    test = probes("validation")
    grid = np.arange(0, 101, 2)/100
    trials = []
    for half in (HALF_LIVES if mode == "time" else (math.log(.5)/math.log(.95),)):
        by_fps = []
        for fps in FPS:
            records = []
            for seed in SEEDS["validation"]:
                rate = .5**(1/half) if mode == "time" else .95
                m, _, _ = fit(data, mode, fps, True, seed, rate)
                records.append(observe(m, test))
            z = {k: np.concatenate([r[k] for r in records]) for k in records[0]}
            known = z["known"]
            f = (z["familiar"][:, None]+1e-12 >= grid).astype(float)
            c = (z["confidence"][:, None]+1e-12 >= grid).astype(float)
            ok = known & z["correct"]
            neg = ~known & z["eligible"]
            by_fps.append((f[ok].T @ c[ok]/known.sum(), f[neg].T @ c[neg]/(~known).sum()))
        good, bad = np.array(by_fps).transpose(1,0,2,3)
        a, b, worst = good.mean(axis=0), bad.mean(axis=0), bad.max(axis=0)
        i,j = min(zip(*np.where(worst <= TARGET)), key=lambda ij: (-a[ij], b[ij], ij))
        trials.append(dict(half_life=half, min_familiarity=grid[i], min_confidence=grid[j],
                           accepted_correct=a[i,j], false_accept=b[i,j], worst=worst[i,j]))
    best = min(trials, key=lambda r: (-r["accepted_correct"],r["false_accept"]))
    return best,trials


def stationary(data, choice):
    # Repeated labeled views for 16 s, followed by 4 s of unlabeled input.
    results = []
    x = data[0][0]
    for fps, refresh in product(FPS, (None, choice["half_life"])):
        m = mn.MushroomBody(learning_rule="decay", decay_mode="time",
                            decay=.5**(1/choice["half_life"]),
                            policy=mn.RejectionPolicy(choice["min_familiarity"], choice["min_confidence"]))
        p = FrameProcessor(m, transform=lambda x:x,
                           keyframes=KeyframePolicy(refresh_after_s=refresh))
        for i in range(16*fps+1):
            p.process(x, label=0, timestamp_ns=round(i*1e9/fps))
        end = m.forward(x)
        for i in range(16*fps+1, 20*fps+1):
            p.process(x, timestamp_ns=round(i*1e9/fps))
        assert m.stats()["samples_seen"] == (5 if refresh else 1)
        results.append(dict(fps=fps, refresh=refresh, writes=m.stats()["samples_seen"],
                            familiarity=end.coverage[0], label=end.label,
                            later_familiarity=m.forward(x).coverage[0], later_label=m.forward(x).label))
    return results


def experiment(out):
    data = training((8,2))
    choice, validation = calibrate(data)
    controls = {mode:calibrate(data, mode)[0] for mode in ("writes","frames")}
    print("validation", choice, flush=True)
    test = probes("test")
    policy = mn.RejectionPolicy(choice["min_familiarity"], choice["min_confidence"])
    runs = []
    configs = [(mode,dedup,mode,RATES[mode],None) for mode,dedup in product(MODES, (False,True))]
    rate = .5**(1/choice["half_life"])
    configs.extend([("time_default", flag, "time", .95, None) for flag in (False,True)])
    configs.extend([("half_only",True,"time",rate,None), ("calibrated",True,"time",rate,policy)])
    for mode, cfg in controls.items():
        configs.append((mode+"_policy", True, mode, .95,
                        mn.RejectionPolicy(cfg["min_familiarity"], cfg["min_confidence"])))
    for name, dedup, mode, retention, reject in configs:
        for fps, seed in product(FPS, SEEDS["test"]):
            m,p,stamp = fit(data, mode, fps, dedup, seed, retention, reject, True)
            stats = m.stats()
            obs = observe(m, test, True)
            before = m.weights.sum()
            # Drive the same source with unlabeled frames for one additional second.
            for step in range(1,fps+1):
                p.process(data[0][0], timestamp_ns=stamp+round(step*1e9/fps))
            ratio = m.weights.sum()/before
            expected = retention**{"writes": 0,"frames": fps,"time": 1}[mode]
            np.testing.assert_allclose(ratio,expected,rtol=2e-14,atol=0)
            assert m.stats()["samples_seen"] == stats["samples_seen"]
            runs.append(dict(config=name, mode=mode, dedup=dedup, fps=fps, seed=seed,
                             decay=retention, writes=stats["samples_seen"], ticks=stats["decay_ticks"],
                             retain_1s=ratio, after_1s=metrics(observe(m,test)), **metrics(obs)))
        print(name, dedup, "passed", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    (out/"comparison.json").write_text(json.dumps(dict(
        version=mn.__version__,python=platform.python_version(),numpy=np.__version__,
        calibration=validation, selected=choice, controls=controls,
        stationary=stationary(data, choice), runs=runs),indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    experiment(parser.parse_args().out)
