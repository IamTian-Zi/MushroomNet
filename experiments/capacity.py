"""Capacity, interference, transfer and performance on matched visual inputs."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter_ns

import numpy as np

import mushroomnet as mn
from mushroomnet.visual_homing import LANDMARKS, STEP_SIZE, camera, home, training_stream


CONFIG = Path(__file__).with_name("capacity.json")
CONDITIONS = ("clean", "displaced", "rotated", "noise", "landmark")
STARTS = [(i, s) for i in range(1, 13) for s in (-1, 1)]


def grid(cfg):
    for n in cfg["sizes"]:
        # The original 5000/50 baseline belongs to two sweeps. Run it once.
        for k in sorted({cfg["fixed_k"], *(round(r*n) for r in cfg["ratios"])}, reverse=True):
            for seed in cfg["seeds"]:
                yield n, k, seed


def capacity(model, cfg):
    """Measure a single channel against a fixed independent bank of novel inputs."""
    rng = np.random.default_rng(cfg["features_seed"])
    probes = [model.forward(rng.standard_normal(750, dtype=np.float32))
              for _ in range(cfg["novel_vectors"])]
    rows = []
    for n in range(1, max(cfg["checkpoints"])+1):
        model.learn(rng.standard_normal(750, dtype=np.float32), 0)
        if n in cfg["checkpoints"]:
            stats = model.stats()
            p = stats["activation_ratio"]
            rows.append(dict(writes=n, independent=1-(1-p)**n, saturation=stats["saturation"][0],
                             novel=[float(s.read()[0]) for s in probes]))
    return rows


def observation(cfg, condition, start, tangent):
    """Return identical scene changes for all configurations and projection seeds."""
    radius, offset, observe = 3., 0., camera
    if condition == "displaced":
        radius += cfg["displacement"]
    elif condition == "rotated":
        offset = math.radians(cfg["rotation_degrees"])
    elif condition == "landmark":
        changed = np.delete(LANDMARKS, cfg["removed_landmark_index"], axis=0)

        def observe(x, y, a):
            return camera(x, y, a, landmarks=changed)
    elif condition == "noise":
        rng = np.random.default_rng([cfg["noise_seed"], start, int(tangent > 0)])

        def observe(x, y, a):
            pn = camera(x, y, a)
            return np.maximum(pn + rng.normal(0, cfg["noise_std"], pn.size), 0).astype(np.float32)
    elif condition != "clean":
        raise ValueError(condition)
    return dict(start_radius=radius, heading_offset=offset, observe=observe)


def at_start(start, tangent, *, start_radius=3., heading_offset=0., observe=camera):
    t = (start-1)*math.tau/12
    return observe(start_radius*math.cos(t), start_radius*math.sin(t),
                   t+tangent*math.pi/2+heading_offset)


def novel_maps(model, cfg):
    rng = np.random.default_rng(cfg["map_seed"])
    rows = []
    for index in range(cfg["novel_maps"]):
        # Preserve each column's dimensions and radius but randomize its bearing.
        landmarks = LANDMARKS.copy()
        angles = rng.uniform(0, math.tau, len(landmarks))
        radii = np.hypot(landmarks[:, 0], landmarks[:, 1])
        landmarks[:, 0] = radii*np.cos(angles)
        landmarks[:, 1] = radii*np.sin(angles)
        for i, s in STARTS:
            x = at_start(i, s, observe=lambda x, y, a: camera(x, y, a, landmarks=landmarks))
            rows.append([index, i, s, *model.predict(x)])
    return rows


def visual(model, cfg):
    model.clear_memory()
    for _, _, side, x in training_stream():
        model.learn(x, side)
    stats = model.stats()
    if stats["samples_seen"] != 192:
        raise RuntimeError("incomplete training stream")
    views, trials = [], []
    for i, s in STARTS:
        for condition in CONDITIONS:
            state = model.forward(at_start(i, s, **observation(cfg, condition, i, s)))
            if condition == "clean":
                base = state.active
            common = np.intersect1d(base, state.active, assume_unique=True).size
            left, right = state.output
            views.append(dict(start=i, tangent=s, condition=condition, common=common,
                              left=left, right=right))
            if condition == "clean" or [i, s] in cfg["perturbed_starts"]:
                # Reset sensor noise so the first image matches the static probe.
                trial = home(model, i, s, trained=True, **observation(cfg, condition, i, s))
                trials.append(dict(start=i, tangent=s, condition=condition, arrived=trial.arrived,
                                   steps=trial.steps, length=trial.steps*STEP_SIZE,
                                   final_distance=trial.final_distance))
    if model.stats()["samples_seen"] != 192:
        raise RuntimeError("memory changed during evaluation")
    return dict(saturation=stats["saturation"].tolist(), views=views, homing=trials,
                novel_maps=novel_maps(model, cfg))


def interference(model, cfg):
    """Revisit v0.4 with real projected views, then test naturally labelled flights."""
    ratio = cfg["count_ratio"]
    pairs = []
    for i, s in STARTS:
        model.clear_memory()
        a = model.forward(at_start(i, s))
        b = model.forward(at_start(i, s, **observation(cfg, "rotated", i, s)))
        # Deliberately conflicting synthetic labels, not the navigation labels.
        for _ in range(ratio):
            a.learn(0)
        b.learn(1)
        common = np.intersect1d(a.active, b.active, assume_unique=True).size
        p = float(b.read()[0])
        if not math.isclose(p, ratio*common / (len(b.active) + ratio*common)):
            raise RuntimeError("pair contamination disagrees with KC intersection")
        pairs.append(dict(start=i, tangent=s, common=common, wrong_share=p))

    model.clear_memory()
    frames = [(model.forward(x), side) for _, _, side, x in training_stream()]
    probes = [(i, s, model.forward(at_start(i, s))) for i, s in STARTS]
    natural = []
    for majority in (None, 0, 1):
        model.clear_memory()
        for state, side in frames:
            for _ in range(ratio if side == majority else 1):
                state.learn(side)
        for i, s, probe in probes:
            a, b = probe.read_evidence()
            natural.append(dict(start=i, tangent=s, majority=majority, left=a, right=b))
    return dict(pairs=pairs, natural=natural)


def peak_rss():
    if sys.platform == "win32":
        import ctypes as ct
        from ctypes import wintypes as wt

        class Counters(ct.Structure):
            _fields_ = [("cb", wt.DWORD), ("faults", wt.DWORD), ("peak", ct.c_size_t),
                        ("rest", ct.c_size_t*7)]
        info = Counters()
        info.cb = ct.sizeof(info)
        current = ct.windll.kernel32.GetCurrentProcess
        current.restype = wt.HANDLE
        get_info = ct.windll.psapi.GetProcessMemoryInfo
        get_info.argtypes = [wt.HANDLE, ct.POINTER(Counters), wt.DWORD]
        if not get_info(current(), ct.byref(info), info.cb):
            raise ct.WinError()
        return info.peak
    import resource
    size = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return size if sys.platform == "darwin" else size*1024


def performance(model, cfg):
    # Neither camera rendering nor reset/model construction is in the timed region.
    inputs = [x for _, _, _, x in training_stream()]
    for x in inputs[:cfg["timing_warmup"]]:
        model.predict(x)
    times = []
    for i in range(cfg["timing_repeats"]):
        x = inputs[i * len(inputs) // cfg["timing_repeats"]]
        begin = perf_counter_ns()
        model.predict(x)
        times.append(perf_counter_ns()-begin)
    return dict(predict_ns=times, storage_bytes=model.stats()["storage_bytes"],
                peak_rss_bytes=peak_rss())


def worker(cfg, task, n, k, seed):
    model = mn.MushroomBody(kc_dim=n, top_k=k, seed=seed, adaptive_k=False,
                            learning_rule="count" if task == "bias" else "binary")
    row = dict(n=n, k=k, seed=seed, version=mn.__version__, numpy=np.__version__,
               python=platform.python_version(), platform=platform.platform())
    if task == "perf":
        row.update(performance(model, cfg))
    elif task == "bias":
        row.update(interference(model, cfg))
    else:
        row["capacity"] = capacity(model, cfg)
        row.update(visual(model, cfg))
    return row


def run_grid(args, cfg, task):
    raw = args.output / "raw"
    raw.mkdir(parents=True, exist_ok=True)

    def run_one(key):
        n, k, seed = key
        path = raw / f"{task}_{n}_{k}_{seed}.json"
        if args.resume and path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            if data["config"] == cfg and data["version"] == mn.__version__:
                return
        command = [sys.executable, "-I", str(Path(__file__).resolve()), "--worker", task,
                   "--config", str(args.config), "--key", str(n), str(k), str(seed)]
        result = subprocess.run(command, check=True, stdout=subprocess.PIPE)
        data = json.loads(result.stdout)
        path.write_text(json.dumps(data, allow_nan=False, separators=(",", ":"))+"\n", encoding="utf-8")
        print(task, n, k, seed, flush=True)

    # Each RSS measurement starts in a fresh interpreter, with no competing grid jobs.
    with ThreadPoolExecutor(max_workers=1 if task == "perf" else args.jobs) as executor:
        list(executor.map(run_one, sorted(grid(cfg), reverse=True)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("results/v0.5"))
    p.add_argument("--config", type=Path, default=CONFIG)
    p.add_argument("--jobs", type=int, default=3)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--stage", choices=("all", "run", "bias", "perf", "summary"), default="all")
    p.add_argument("--worker", choices=("run", "bias", "perf"), help=argparse.SUPPRESS)
    p.add_argument("--key", nargs=3, type=int, help=argparse.SUPPRESS)
    args = p.parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    if args.worker:
        print(json.dumps(dict(config=cfg, **worker(cfg, args.worker, *args.key)), allow_nan=False))
        return
    for task in ("run", "bias", "perf"):
        if args.stage in ("all", task):
            run_grid(args, cfg, task)
    if args.stage in ("all", "summary"):
        if __package__:
            from .capacity_summary import summarize
        else:
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            from capacity_summary import summarize
        summarize(args.output, cfg, list(grid(cfg)))


if __name__ == "__main__":
    main()
