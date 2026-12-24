"""Reproduce the v1.3 memory ablation and paced push-image measurements."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import platform
import time
from tempfile import TemporaryDirectory

import numpy as np

import mushroomnet as mn
from mushroomnet.stream import FrameProcessor, KeyframePolicy, VideoStream
from mushroomnet.visual_homing import camera, LANDMARKS

RULES = ("binary", "count", "decay")
SEEDS = (123, 456, 789)
POLICIES = {
    "all": {},
    "cap": {"max_fps": 30},
    "change": {"keyframes": KeyframePolicy(history=0)},
    "overlap": {"keyframes": KeyframePolicy(min_change=0)},
    "both": {"keyframes": KeyframePolicy()},
    "cap_both": {"max_fps": 30, "keyframes": KeyframePolicy()},
}


def view(r, angle, side, offset, scene=LANDMARKS):
    heading = angle + (2*side-1)*math.pi/2 + math.radians(offset)
    return camera(r*math.cos(angle), r*math.sin(angle), heading, landmarks=scene)


def training(bursts):
    # Two short visits per direction at each pose. Include small yaw variations.
    rows, labels = [], []
    for r in (1., 2.4):
        for i in range(48):
            for visit in (0, 1):
                for side, n in enumerate(bursts):
                    for shift in np.linspace(-.6, .6, n):
                        rows.append(view(r, math.tau*i/48, side, shift+.08*visit))
                        labels.append(side)
    return np.array(rows), np.array(labels)


def validation():
    rng = np.random.default_rng(13042)
    radii = np.hypot(*LANDMARKS[:, :2].T)
    known, labels, novel = [], [], []
    for j in range(9):
        scene = LANDMARKS.copy()
        if j:
            bearings = rng.uniform(0, math.tau, len(scene))
            scene[:, 0] = radii*np.cos(bearings)
            scene[:, 1] = radii*np.sin(bearings)
        for i in range(12):
            for side in (0, 1):
                for yaw in (-10, 0, 10):
                    x = view(3., i*math.tau/12, side, yaw, scene)
                    if j:
                        novel.append(x)
                    else:
                        known.append(x)
                        labels.append(side)
    return known, np.array(labels), novel


def run(data, test, rule, seed, policy):
    x, y = data
    known, labels, novel = test
    m = mn.MushroomBody(seed=seed, learning_rule=rule)
    p = FrameProcessor(m, transform=lambda row: row, **POLICIES[policy])
    keep = []
    elapsed = []
    for i, (row, label) in enumerate(zip(x, y)):
        start = time.perf_counter_ns()
        result = p.process(row, label=label, timestamp_ns=round(i * 1e9 / 120))
        elapsed.append(time.perf_counter_ns()-start)
        if result is not None and result.write_reason == "written":
            keep.append(i)
    ref = mn.MushroomBody(seed=seed, learning_rule=rule)
    ref.fit(x[keep], y[keep])
    saved = m.to_bytes()
    assert saved == ref.to_bytes()
    states = [m.forward(row) for row in known]
    scores = np.stack([s.output for s in states])
    np.testing.assert_array_equal(scores, ref.predict_batch(np.array(known), simd=False))
    target = scores[np.arange(len(labels)), labels]
    other = scores[np.arange(len(labels)), 1-labels]
    share = np.divide(other, target+other, out=np.full_like(other, .5), where=target+other > 0)
    correct = target > other
    false_accept = sum(not m.forward(row).unknown for row in novel)
    stats = m.stats()
    assert stats["samples_seen"] == len(keep) == p.write_counts["written"]
    assert m.to_bytes() == saved
    return dict(seed=seed, rule=rule, policy=policy, inputs=len(y), processed=p.processed,
                limited=p.rate_limited, reasons=dict(p.write_counts), writes=len(keep),
                writes_by_label=np.bincount(y[keep], minlength=2).tolist(),
                occupancy=stats["occupancy"].tolist(), mean_occupancy=float(np.mean(stats["occupancy"])),
                wrong_share=float(share.mean()), right_wrong_share=float(share[labels == 1].mean()),
                accuracy=float(correct.mean()), right_accuracy=float(correct[labels == 1].mean()),
                accepted_correct=sum(s.label == int(k) for s,k in zip(states,labels))/len(labels),
                false_accept=false_accept/len(novel), known=len(labels), novel=len(novel),
                elapsed_us_per_input=float(np.mean(elapsed)/1000), exact_replay=True)


def memory(out):
    test = validation()
    records = []
    for scenario, bursts in [("balanced", (4, 4)), ("skew", (8, 2))]:
        data = training(bursts)
        for j, seed in enumerate(SEEDS):
            for rule in RULES:
                keys = list(POLICIES)
                for name in keys[j:]+keys[:j]:
                    records.append(dict(scenario=scenario, **run(data, test, rule, seed, name)))
            print(scenario, seed, "exact replay", flush=True)
    (out/"memory.json").write_text(json.dumps(records, indent=2)+"\n")


def capacity(out):
    """Accumulate routes without resetting weights. Query the first route after each block."""
    known, labels, _ = validation()
    rng = np.random.default_rng(13043)
    radii = np.hypot(*LANDMARKS[:, :2].T)
    jobs = []
    for seed in SEEDS:
        for rule in RULES:
            for policy in ("all", "both"):
                m = mn.MushroomBody(seed=seed, learning_rule=rule)
                jobs.append((seed, rule, policy, FrameProcessor(
                    m, transform=lambda x: x, **POLICIES[policy])))
    records = []
    for route in range(16):
        scene = LANDMARKS.copy()
        if route:
            angles = rng.uniform(0, math.tau, len(scene))
            scene[:, 0], scene[:, 1] = radii*np.cos(angles), radii*np.sin(angles)
        data = [(view(2.4, i*math.tau/48, side, yaw, scene), side)
                for i in range(48) for side in (0, 1) for yaw in np.linspace(-.6, .6, 8)]
        for seed, rule, policy, p in jobs:
            p.reset_history()
            for x,y in data:
                p.process(x, label=y)
            if route+1 in (1, 4, 8, 16):
                m = p.model
                scores = m.predict_batch(np.array(known), threads=1)
                margin = scores[np.arange(len(labels)), labels] - scores[np.arange(len(labels)), 1-labels]
                records.append(dict(routes=route+1, seed=seed, rule=rule, policy=policy,
                                    inputs=p.received, writes=p.write_counts["written"],
                                    occupancy=float(np.mean(m.stats()["occupancy"])),
                                    first_accuracy=float(np.mean(margin > 0))))
    (out/"capacity.json").write_text(json.dumps(records, indent=2)+"\n")


def silent_video(out):
    """Train once by file and once by separate decoded image callbacks."""
    from video_v12 import N, cv, render, decoded
    cv.setNumThreads(1)
    records = []
    with TemporaryDirectory() as temp:
        path = Path(temp)/"silent.avi"
        render(path)
        labels = [(i//90) % 2 for i in range(N)]
        for rule in RULES:
            model = mn.MushroomBody(learning_rule=rule)
            p = FrameProcessor(mn.MushroomBody(learning_rule=rule), keyframes=KeyframePolicy())
            with VideoStream(model, path, latest=False, fps=0, labels=labels,
                             keyframes=KeyframePolicy()) as stream:
                for r, image in zip(stream, decoded(path), strict=True):
                    ref = p.process(image, label=labels[r.index])
                    assert (r.index, r.decision, r.write_reason) == (
                        ref.index, ref.decision, ref.write_reason)
                    np.testing.assert_array_equal(r.state.active, ref.state.active)
                    np.testing.assert_array_equal(r.state.output, ref.state.output)
            assert stream.processed == N and model.to_bytes() == p.model.to_bytes()
            records.append(dict(rule=rule, frames=N, reasons=dict(p.write_counts), exact=True))
    (out/"silent_video.json").write_text(json.dumps(records, indent=2)+"\n")


def timing(out):
    from video_v12 import cv, render, decoded
    cv.setNumThreads(1)
    records = []
    with TemporaryDirectory() as temp:
        path = Path(temp)/"source.avi"
        render(path)
        # Predecode a small ring. Each image is delivered four times, at 60 Hz.
        from itertools import islice
        ring = list(islice(decoded(path), 45))
        for k in range(9):
            rule = RULES[k % 3]
            rotation = (k % 3 + k // 3) % 3
            jobs = ["all", "both", "cap_both"]
            for policy in jobs[rotation:]+jobs[:rotation]:
                m = mn.MushroomBody(learning_rule=rule)
                p = FrameProcessor(m, **POLICIES[policy])
                calls, completed, age, ids, reasons = [], [], [], [], Counter()
                start_cpu = time.process_time_ns()
                origin = time.perf_counter_ns()
                for i in range(180):
                    due = origin + round(i*1e9/60)
                    wait = due - time.perf_counter_ns()
                    if wait > 0:
                        time.sleep(wait/1e9)
                    before = time.perf_counter_ns()
                    r = p.process(ring[i//4], label=i//60 % 2)
                    end = time.perf_counter_ns()
                    calls.append(end-before)
                    if r is not None:
                        ids.append(i)
                        completed.append(end-before)
                        age.append(end-due)
                        reasons[r.write_reason] += 1
                cpu = time.process_time_ns() - start_cpu
                if policy == "cap_both":
                    # Wall-clock cap can skip more than half in the presence of jitter.
                    assert p.rate_limited and len(ids) < len(calls)
                def pct(a):
                    return (np.percentile(a, [50, 95, 99])/1e6).tolist()
                records.append(dict(round=k//3+1, rule=rule, policy=policy,
                                    inputs=len(calls), processed=len(ids),
                                    rate_limited=p.rate_limited, reasons=dict(reasons),
                                    process_ms=pct(completed), scheduled_ms=pct(age),
                                    mean_ms_per_input=float(np.mean(calls)/1e6),
                                    cpu_ms=cpu/1e6, indices=ids))
                print(rule, policy, p.processed, p.write_counts["written"], flush=True)
    (out/"timing.json").write_text(json.dumps(dict(
        os=platform.platform(), python=platform.python_version(), numpy=np.__version__,
        opencv=cv.__version__, version=mn.__version__, percentile=[50,95,99],
        runs=records), indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--only", choices=["memory", "timing", "capacity", "silent_video"])
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for fn in (memory, capacity, timing, silent_video):
        if args.only in (None, fn.__name__):
            fn(args.out)
