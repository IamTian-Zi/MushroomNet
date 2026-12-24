"""Run python benchmarks/video_v12.py OUTPUT_DIR. Requires video extra and psutil."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

import cv2 as cv
import numpy as np
import psutil

import mushroomnet as mn
from mushroomnet.stream import VideoStream, sobel_features

N = 360
SIZE = (640, 480)
COLUMNS = ("index", "schedule_lag", "read", "queue", "preprocess", "forward",
           "decision", "processing", "latency", "rss_bytes")


def render(path):
    """Deterministic synthetic motion. Write a real, seek-free MJPEG test file."""
    w, h = SIZE
    rng = np.random.default_rng(123)
    board = rng.integers(0, 255, (32, 48, 3), dtype=np.uint8)
    board = cv.resize(board, (2*w, 2*h), interpolation=cv.INTER_LINEAR)
    for x, y, r in rng.integers([0, 0, 4], [2*w, 2*h, 35], (220, 3)):
        cv.circle(board, (int(x), int(y)), int(r), (60, 120, 40), 3)
    writer = cv.VideoWriter(str(path), cv.VideoWriter_fourcc(*"MJPG"), 60, SIZE)
    if not writer.isOpened():
        raise RuntimeError("MJPG writer unavailable")
    try:
        for i in range(N):
            angle = 2 * math.pi * i / N
            x = int(w * (.5 + .43 * math.cos(angle)))
            y = int(h * (.5 + .4 * math.sin(2 * angle)))
            writer.write(board[y:y+h, x:x+w])
    finally:
        writer.release()


def decoded(path):
    cap = cv.VideoCapture(str(path))
    try:
        for _ in range(N):
            ok, x = cap.read()
            if not ok:
                raise RuntimeError("truncated fixture")
            yield x
    finally:
        cap.release()


def fingerprint(state):
    # Use fixed-size records during timing. Recompute them from direct synchronous
    # calls in a separate pass, outside the memory and timing measurements.
    d = hashlib.sha256(state.active.tobytes())
    d.update(state.output.tobytes())
    d.update(repr(state.decide()).encode())
    return d.digest()


def run(path, out, fps, stall, latest):
    proc = psutil.Process()
    m = mn.MushroomBody()
    # Populate memory from equally spaced viewpoints. No labels are evaluated.
    for i, frame in enumerate(decoded(path)):
        if i % 15 == 0:
            m.learn(sobel_features(frame), (i // 90) % 2)
    del frame
    before = m.to_bytes()
    records = np.zeros((N, len(COLUMNS)), np.int64)
    hashes = np.zeros(N, dtype="V32")
    base = proc.memory_info().rss
    with VideoStream(m, path, fps=fps, latest=latest) as s:
        for j, r in enumerate(s):
            records[j] = (r.index, r.read_started_ns-r.scheduled_ns,
                          r.ready_ns-r.read_started_ns, r.started_ns-r.ready_ns,
                          r.encoded_ns-r.started_ns, r.predicted_ns-r.encoded_ns,
                          r.finished_ns-r.predicted_ns, r.finished_ns-r.started_ns,
                          r.finished_ns-r.scheduled_ns, proc.memory_info().rss)
            hashes[j] = fingerprint(r.state)
            if stall:
                time.sleep(stall / 1000)
    memory = proc.memory_info()
    records = records[:s.processed]
    indices = records[:, 0]
    assert len(records) and indices[-1] == N-1 and np.all(np.diff(indices) > 0)
    assert s.received == N == s.processed + s.dropped
    assert np.array_equal(records[:, 1:7].sum(axis=1), records[:, 8])
    assert before == m.to_bytes()
    ref = mn.MushroomBody.from_bytes(before)
    expected = dict(zip(indices, hashes[:len(records)]))
    for i, frame in enumerate(decoded(path)):
        if i in expected:
            state = ref.forward(sobel_features(frame))
            assert fingerprint(state) == expected[i].tobytes(), i
    assert ref.to_bytes() == before
    with out.with_suffix(".csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([n if n in ("index", "rss_bytes") else n + "_ns" for n in COLUMNS])
        writer.writerows(records)
    answer = dict(fps=fps, latest=latest, delay_ms=stall, read=s.received,
                  processed=s.processed, dropped=s.dropped, exact=True,
                  base_rss=base, peak_sampled_rss=int(records[:, -1].max()),
                  end_rss=memory.rss, process_high_water=getattr(memory, "peak_wset", None),
                  model_bytes=m.stats()["storage_bytes"])
    out.with_suffix(".json").write_text(json.dumps(answer))
    print(out.name, s.processed, "processed,", s.dropped, "dropped, P99 ms",
          round(np.percentile(records[:, 8], 99)/1e6, 3), flush=True)


def report(out, cases):
    result = {}
    for name, runs in cases.items():
        data = [json.loads(p.with_suffix(".json").read_text()) for p in runs]
        rows = np.vstack([np.loadtxt(p.with_suffix(".csv"), delimiter=",",
                                     dtype=np.int64, skiprows=1, ndmin=2) for p in runs])
        total = sum(d["read"] for d in data)
        rate = data[0]["fps"]
        result[name] = dict(
            runs=data, total=total, processed=len(rows), dropped=total-len(rows),
            drop_pct=100*(total-len(rows))/total,
            late=int((rows[:, 8] > 1e9 / rate).sum()),
            max_rss_mib=max(d["peak_sampled_rss"] for d in data)/2**20,
            max_rss_delta_mib=max(d["peak_sampled_rss"]-d["base_rss"] for d in data)/2**20,
            ms={k: (np.percentile(rows[:, i], [50, 95, 99, 100])/1e6).tolist()
                for i, k in enumerate(COLUMNS) if k not in ("index", "rss_bytes")})
    meta = dict(version=mn.__version__, python=platform.python_version(), os=platform.platform(),
                cpu=platform.processor(), numpy=np.__version__, opencv=cv.__version__,
                psutil=psutil.__version__, resolution=SIZE, codec="MJPG",
                percentiles=[50, 95, 99, 100], cases=result)
    (out/"summary.json").write_text(json.dumps(meta, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--worker", nargs=4)
    args = parser.parse_args()
    cv.setNumThreads(1)
    if args.worker:
        path, fps, delay, latest = args.worker
        run(Path(path), args.out, int(fps), int(delay), bool(int(latest)))
    else:
        args.out.mkdir(parents=True, exist_ok=True)
        cases = {}
        with TemporaryDirectory() as folder:
            path = Path(folder)/"motion.avi"
            render(path)
            jobs = [(f"fps{n}", n, 0, 1) for n in (30, 60, 120)]
            for turn in range(3):
                for name, n, delay, latest in jobs[turn:] + jobs[:turn]:
                    dest = args.out / f"{name}-{turn+1}"
                    cases.setdefault(name, []).append(dest)
                    subprocess.run([sys.executable, __file__, dest, "--worker", path,
                                    str(n), str(delay), str(latest)], check=True)
            for name, latest in [("overload", 1), ("ordered", 0)]:
                dest = args.out / name
                cases[name] = [dest]
                subprocess.run([sys.executable, __file__, dest, "--worker", path,
                                "120", "15", str(latest)], check=True)
        report(args.out, cases)
