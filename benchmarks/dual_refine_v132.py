"""Compare the two optional v1.3.2 configurations on identical causal streams."""
import argparse
from copy import copy
import json
import math
from pathlib import Path

import numpy as np

from dual_v132 import (FPS, GAPS, SEEDS, DualMemory, FrameProcessor, LANDMARKS,
                       TemporalPolicy, clips, metrics, simulate, teach, training, view)

OLD = (.32, .12)
NEW = (.20, .08)
PROJECTION = .975
POLICY = TemporalPolicy(confirmations=2, max_misses=2)
EXTRA = (1423, 1531, 1637)


def extra_clips():
    rng = np.random.default_rng(13203)
    radii = np.hypot(*LANDMARKS[:, :2].T)
    rows, labels = [], []
    for route in range(13):
        scene = LANDMARKS.copy()
        if route:
            angles = rng.uniform(0, math.tau, len(scene))
            scene[:, 0], scene[:, 1] = radii*np.cos(angles), radii*np.sin(angles)
        for i in range(12):
            for side in (0, 1):
                start = (i+.25)*math.tau/12
                rows.append([view(3., start+math.radians(.25*(f-4)), side, 2.5*(f-4), scene)
                             for f in range(9)])
                labels.append(side if not route else -1)
    return np.array(rows), np.array(labels)


def stress_clips():
    # Same motion on each side of the event. No source timestamp discontinuity.
    rows, labels = [], []
    for i in range(24):
        for side in (0, 1):
            start = (i+.25)*math.tau/24
            rows.append([[view(3., start+math.radians(.15*(f-9)), s, f-9)
                          for f in range(22)] for s in (side, 1-side)])
            labels.append(side)
    a, y = np.array(rows), np.array(labels)
    for name, n in (("clear", 2), ("black1", 1), ("black2", 2), ("black4", 4),
                    ("partial2", 2), ("turn", 0), ("turn_black2", 2)):
        x = a[:, 0, :18+n].copy()
        if name.startswith("turn"):
            x[:, 9:9+n] = 0
            x[:, 9+n:] = a[:, 1, 9+n:18+n]
        elif name.startswith("black"):
            x[:, 9:9+n] = 0
        elif name == "partial2":
            mask = x[:, 9:11].reshape(len(y), 2, 25, 30)
            mask[:, :, :, 10:20] = 0
            assert np.shares_memory(mask, x)
        yield name, x, y, n


def event_metrics(name, pred, y, n):
    pre = pred[:, 8] == y
    region = pred[:, 9:9+n]
    post = pred[:, 9+n:]
    target = 1-y if name.startswith("turn") else y
    correct = post == target[:, None]
    hit = correct.any(1)
    return dict(clips=len(y), before=int(pre.sum()), hits=int(hit.sum()),
                first=int(correct[:, 0].sum()), resumed=int((pre & correct[:, 0]).sum()),
                wrong_frames=int(((post >= 0) & ~correct).sum()),
                correct_frames=int(correct.sum()), frames=post.size,
                during_outputs=int((region >= 0).sum()),
                during_wrong=int(((region >= 0) & (region != y[:, None])).sum()),
                misses=int((~hit).sum()), delay_frames=correct[hit].argmax(1).tolist())


def reference_projection(m, x):
    # SVD provides an independent reference for incremental orthogonalization.
    flat = x.reshape(-1, x.shape[-1]).astype(float)
    flat /= np.maximum(np.linalg.norm(flat, axis=1, keepdims=True), 1e-12)
    scores = []
    for label in range(m.short.output_dim):
        rows = [m._space.vectors[i] for i, row in m._confirmed.rows.items() if row[1] == label]
        _, s, vt = np.linalg.svd(np.asarray(rows, float), full_matrices=False)
        scores.append(np.linalg.norm(flat @ vt[s > 1e-9].T, axis=1))
    return np.stack(scores, axis=1).reshape(*x.shape[:2], -1)


def confirm(label, misses):
    # Two adjacent accepted frames start a track. Explicitly search prior outputs
    # after each dropout. All test frames are distinct timestamps at 60 Hz.
    result = np.full_like(label, -1)
    for i in range(1, label.shape[1]):
        valid = (label[:, i] == label[:, i-1]) & (label[:, i] >= 0)
        for gap in range(1, min(misses+1, i)):
            valid |= ((result[:, i-1-gap] == label[:, i]) &
                      (label[:, i-gap:i] == -1).all(1))
        result[valid, i] = label[valid, i]
    return result


def run_clips(model, x, gap, optimized):
    # Only the short model's clock advances. Share read-only long patterns and
    # derived bases across clips, with a fresh clock and history per clip.
    saved = model.to_bytes()
    m = copy(model)
    checkpoint = m.short.to_bytes()
    preds = np.full(x.shape[:2], -1, int)
    raw = np.empty((*x.shape[:2], 3))
    observed = np.full(x.shape[:2], np.nan)
    for j, clip in enumerate(x):
        m._short = type(model.short).from_bytes(checkpoint)
        m.advance_decay(seconds=gap)
        p = FrameProcessor(m, transform=lambda t:t,
                           temporal=POLICY if optimized else TemporalPolicy())
        for i, frame in enumerate(clip):
            r = p.process(frame, timestamp_ns=round(i*1e9/FPS))
            short = r.state.decide().label
            raw[j, i] = [short if short is not None else -1, *r.long_scores]
            if r.projection is not None:
                observed[j, i] = r.projection
            if r.decision.label is not None:
                preds[j, i] = r.decision.label
    assert saved == model.to_bytes()
    if not optimized:
        np.testing.assert_array_equal(preds, simulate(raw, *OLD, True))
        return preds, raw, None
    projected = reference_projection(model, x)
    fused = simulate(raw, *NEW, False)
    best = np.take_along_axis(projected, fused[:, :, None], 2)[:, :, 0]
    np.testing.assert_allclose(observed, np.where(fused >= 0, best, np.nan), atol=1e-10)
    verified = np.where(best >= PROJECTION, fused, -1)
    # Distinguish hard conflicts from misses that can preserve a track.
    other = simulate(np.dstack((np.full_like(fused, -1), raw[:, :, 1:])), *NEW, False)
    verified[(other >= 0) & (raw[:, :, 0] >= 0) & (fused == -1)] = -2
    np.testing.assert_array_equal(preds, confirm(verified, POLICY.max_misses))
    return preds, raw, verified


def evaluate(out):
    data = training((8, 2))
    rows, events, sizes = [], [], []
    for split, seeds in (("validation", SEEDS["validation"]), ("test", SEEDS["test"]),
                         ("extra", EXTRA)):
        x, y = extra_clips() if split == "extra" else clips(split)
        for seed in seeds:
            old, _ = teach(data, seed, True, OLD)
            new, _ = teach(data, seed, True, NEW, min_projection=PROJECTION)
            assert old.short.to_bytes() == new.short.to_bytes()
            assert old._confirmed.rows == new._confirmed.rows
            saved = new.to_bytes()
            new = DualMemory.from_bytes(saved)
            assert saved == new.to_bytes()
            sizes.append(dict(seed=seed, old=len(old.to_bytes()), new=len(saved),
                              confirmed=len(new._confirmed.rows)))
            for gap in GAPS:
                base, raw, _ = run_clips(old, x, gap, False)
                opt, check, verified = run_clips(new, x, gap, True)
                np.testing.assert_array_equal(raw, check)
                modes = dict(original=base, relaxed=simulate(raw, *NEW, True),
                             verified=simulate_three(verified),
                             two=confirm(verified, 0), optimized=opt)
                for mode, pred in modes.items():
                    rows.append(dict(seed=seed, split=split, gap=gap, mode=mode,
                                     **metrics(y, pred)))
            print(split, seed, "ok", flush=True)
            if split == "extra":
                for name, seq, target, n in stress_clips():
                    before, raw, _ = run_clips(old, seq, 0, False)
                    after, check, verified = run_clips(new, seq, 0, True)
                    np.testing.assert_array_equal(raw, check)
                    for mode, pred in (("original", before), ("two", confirm(verified, 0)),
                                       ("optimized", after)):
                        events.append(dict(seed=seed, mode=mode, event=name,
                                           **event_metrics(name, pred, target, n)))
                print("stress", seed, "ok", flush=True)
        out.mkdir(exist_ok=True, parents=True)
        (out/"refinement.json").write_text(json.dumps(dict(
            fps=FPS, old=OLD, new=NEW, min_projection=PROJECTION, misses=POLICY.max_misses,
            sizes=sizes, records=rows, events=events), indent=2)+"\n")


def simulate_three(label):
    out = np.full_like(label, -1)
    out[:, 2:] = np.where((label[:, 2:] >= 0) & (label[:, 2:] == label[:, 1:-1]) &
                          (label[:, 2:] == label[:, :-2]), label[:, 2:], -1)
    return out


def timing(out):
    from itertools import islice
    from tempfile import TemporaryDirectory
    from time import perf_counter_ns as clock, sleep
    from video_v12 import cv, decoded, render

    cv.setNumThreads(1)
    with TemporaryDirectory() as tmp:
        movie = Path(tmp)/"route.avi"
        render(movie)
        images = list(islice(decoded(movie), 60))
    data = training((8, 2))
    x, y = extra_clips()
    probes = x[y >= 0].reshape(-1, 750)
    old, _ = teach(data, EXTRA[0], True, OLD)
    new, _ = teach(data, EXTRA[0], True, NEW, min_projection=PROJECTION)
    modes = {"original": (old.to_bytes(), TemporalPolicy()), "optimized": (new.to_bytes(), POLICY)}
    records = []
    for rep in range(4):
        for mode in list(modes)[::1 if rep % 2 == 0 else -1]:
            saved, policy = modes[mode]
            load = []
            for _ in range(3):
                start = clock()
                m = DualMemory.from_bytes(saved)
                load.append(clock() - start)
            p = FrameProcessor(m, transform=lambda x:x, temporal=policy)
            core = []
            for i, frame in enumerate(probes):
                if i % 9 == 0:
                    p.reset_history()
                t = clock()
                p.process(frame, timestamp_ns=round(i*1e9/FPS))
                core.append(clock()-t)
            p = FrameProcessor(DualMemory.from_bytes(saved), temporal=policy)
            for f in images[:5]:
                p.process(f, timestamp_ns=0)
            p.reset_history()
            image, scheduled = [], []
            start = clock()
            for i, frame in enumerate(images):
                stamp = round(i*1e9/FPS)
                target = start+stamp
                wait = target-clock()
                if wait > 0:
                    sleep(wait/1e9)
                t = clock()
                p.process(frame, timestamp_ns=stamp)
                end = clock()
                image.append(end-t)
                scheduled.append(end-target)
            records.append(dict(mode=mode, load=load, core=core, image=image, scheduled=scheduled))
    summary = {mode:{key:(np.percentile(np.concatenate([r[key] for r in records
                    if r["mode"] == mode]), [50, 95, 99])/1e6).tolist()
                    for key in ("load","core","image","scheduled")} for mode in modes}
    print(summary)
    out.mkdir(exist_ok=True, parents=True)
    (out/"refinement_latency.json").write_text(json.dumps(dict(
        percentiles=[50,95,99], milliseconds=summary, blocks_ns=records), indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--timing", action="store_true")
    args = parser.parse_args()
    (timing if args.timing else evaluate)(args.out)

