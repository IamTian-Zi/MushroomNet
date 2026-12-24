"""Two labeled passes and independent causal clips. See results/v1.3.2/README.md."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np

if "--old" in sys.argv:
    sys.path.insert(0, sys.argv[sys.argv.index("--old")+1])
import mushroomnet as mn
from mushroomnet.stream import FrameProcessor, KeyframePolicy
from keyframes_v13 import training, view, LANDMARKS
if mn.__version__ == "1.3.2":
    from mushroomnet.stream import DualMemory, TemporalPolicy

CLIP = 9
FPS = 60
SEEDS = {"validation": (101,202,303), "test": (123,456,789)}
GAPS = (0,16)
MODES = ("base","temporal","dual","combined")


def short(seed):
    return mn.MushroomBody(learning_rule="decay", decay_mode="time", seed=seed,
                           decay=.5**.25, policy=mn.RejectionPolicy(.78,.58))


def teach(data, seed, dual, thresholds=None, **dual_options):
    m = short(seed)
    if dual:
        m = DualMemory(m, policy=mn.RejectionPolicy(*thresholds), **dual_options)
    p = FrameProcessor(m, transform=lambda x:x, keyframes=KeyframePolicy())
    counts = Counter()
    x,y = data
    for j in range(2):
        for i in range(0,len(x),2):
            r = p.process(x[i], label=y[i], timestamp_ns=round((i+j*len(x))*1e9/120))
            if dual:
                counts[r.memory_event] += 1
    return m, {k:v for k,v in counts.items() if k}


def clips(split):
    rng = np.random.default_rng(13201 if split=="validation" else 13202)
    phase = .5 if split == "validation" else 0
    radii = np.hypot(*LANDMARKS[:, :2].T)
    rows, labels = [], []
    for route in range(13):
        scene = LANDMARKS.copy()
        if route:
            angles = rng.uniform(0, math.tau, len(scene))
            scene[:,0], scene[:,1] = radii*np.cos(angles), radii*np.sin(angles)
        for i in range(12):
            for side in (0,1):
                start = (i+phase)*math.tau/12
                rows.append([view(3.,start+math.radians(.25*(f-4)),side,2.5*(f-4),scene)
                             for f in range(CLIP)])
                labels.append(side if not route else -1)
    return np.array(rows),np.array(labels)


def replay(m, x, gap, mode, collect=False):
    dual = mode in ("dual","combined")
    temporal = mode in ("temporal","combined")
    m = type(m).from_bytes(m.to_bytes())
    m.advance_decay(seconds=gap)
    saved = m.to_bytes()
    result = []
    for clip in x:
        clone = type(m).from_bytes(saved)
        opts = {"temporal":TemporalPolicy()} if temporal else {}
        p = FrameProcessor(clone,transform=lambda x:x, **opts)
        row = []
        for i,features in enumerate(clip):
            r = p.process(features, timestamp_ns=round(i*1e9/FPS))
            label = r.decision.label
            if collect:
                s = r.state.decide().label
                row.append([s if s is not None else -1, *r.long_scores])
            else:
                row.append(label if label is not None else -1)
        result.append(row)
    return np.array(result)


def metrics(labels,pred):
    known = labels >= 0
    correct = pred[known] == labels[known,None]
    false = pred[~known] >= 0
    any_correct = correct.any(axis=1)
    delay = correct[any_correct].argmax(axis=1) * 1000/FPS
    return dict(accepted_correct=float(correct.mean()), false_accept=float(false.mean()),
                wrong=float(((pred[known]>=0)&~correct).mean()),
                known_clip=float(any_correct.mean()), novel_clip=float(false.any(axis=1).mean()),
                first_ms=float(np.median(delay)) if len(delay) else None,
                after_warmup=float(correct[:,2:].mean()), known_frames=int(correct.size),
                novel_frames=int(false.size))


def simulate(raw,fam,conf,temporal):
    # Independent array implementation used to check the streaming decisions.
    s = raw[:,:,0].astype(int)
    a,b = raw[:,:,1],raw[:,:,2]
    use = (np.maximum(a,b)+1e-12 >= fam) & (abs(a-b)+1e-12 >= conf) & (a!=b)
    label = (b>a).astype(int)
    fused = np.where(use,np.where((s>=0)&(s!=label),-1,label),s)
    if not temporal:
        return fused
    out = np.full_like(fused,-1)
    out[:,2:] = np.where((fused[:,2:]==fused[:,1:-1])&(fused[:,2:]==fused[:,:-2]),fused[:,2:],-1)
    return out


def calibrate(data):
    x,labels = clips("validation")
    raw = {gap:[] for gap in GAPS}
    for seed in SEEDS["validation"]:
        m,_ = teach(data,seed,True,(.42,.25))
        for gap in GAPS:
            raw[gap].append(replay(m,x,gap,"dual",True))
    raw = {gap:np.concatenate(rows) for gap,rows in raw.items()}
    y = np.tile(labels,3)
    choices = []
    for f in range(24,61,2):
        for c in range(8,43,2):
            scores = [metrics(y,simulate(raw[g],f/100,c/100,True)) for g in GAPS]
            choices.append(dict(thresholds=[f/100,c/100],
                                worst=max(s["false_accept"] for s in scores),
                                correct=sum(s["accepted_correct"] for s in scores)/2))
    return min(choices,key=lambda z:(max(0,z["worst"]-.05),-z["correct"],z["worst"]))


def evaluate(out, old):
    data = training((8,2))
    selected = calibrate(data)
    print("validation",selected,flush=True)
    thresholds = selected["thresholds"]
    x,labels = clips("test")
    records = []
    for seed in SEEDS["test"]:
        base,_ = teach(data,seed,False)
        m, events = teach(data,seed,True,thresholds)
        default = DualMemory(base).policy
        reference,_ = teach(data,seed,True,(default.min_familiarity,default.min_confidence))
        assert base.to_bytes() == m.short.to_bytes()
        saved = m.to_bytes()
        assert DualMemory.from_bytes(saved).to_bytes() == saved
        with TemporaryDirectory() as folder:
            dest = Path(folder)/"old.npz"
            subprocess.run([sys.executable,__file__,"--old",old,"--seed",str(seed),dest],check=True)
            with np.load(dest) as ref:
                assert base.to_bytes() == ref["saved"].tobytes()
                previous = [ref[str(g)] for g in GAPS]
        for h,gap in enumerate(GAPS):
            aged = DualMemory.from_bytes(saved)
            aged.advance_decay(seconds=gap)
            short_ratio = aged.short.weights.sum()/base.weights.sum()
            # Freeze the KC set to isolate decay from read-time adaptive K.
            evidence = []
            for frame in x[0]:
                active = tuple(m.short.encode(frame).tolist())
                snapshot = m.short.forward(frame).decide()
                before = m._read(active,snapshot)[0]
                after = aged._read(active,snapshot)[0]
                evidence.append((before.sum(),after.sum()))
            mass = np.sum(evidence,axis=0)
            long_ratio = float(mass[1]/mass[0])
            np.testing.assert_allclose(long_ratio,.5**(gap/m.stats()["half_life_s"]),rtol=1e-13)
            np.testing.assert_allclose(short_ratio,.5**(gap/4),rtol=1e-13)
            raw = replay(m,x,gap,"dual",True)
            assert np.array_equal(raw[:,:,0],previous[h])
            default_pred = simulate(raw,default.min_familiarity,default.min_confidence,True)
            np.testing.assert_array_equal(default_pred,replay(reference,x,gap,"combined"))
            records.append(dict(seed=seed,mode="default_long",gap=gap,
                                **metrics(labels,default_pred)))
            for mode in MODES:
                use_dual = mode in ("dual","combined")
                pred = replay(m if use_dual else base,x,gap,mode)
                if mode == "base":
                    np.testing.assert_array_equal(pred,previous[h])
                else:
                    expected = simulate(raw,*(thresholds if use_dual else (2,2)),mode!="dual")
                    np.testing.assert_array_equal(pred,expected)
                records.append(dict(seed=seed,mode=mode,gap=gap,
                                    short_retained=float(short_ratio),
                                    long_retained=long_ratio if use_dual else None,
                                    events=events if use_dual else {},
                                    confirmed=m.stats()["confirmed"] if use_dual else 0,
                                    bytes=len(saved) if use_dual else len(base.to_bytes()),
                                    **metrics(labels,pred)))
            print("exact", seed, gap, flush=True)
    out.mkdir(parents=True,exist_ok=True)
    (out/"comparison.json").write_text(json.dumps(dict(version=mn.__version__, fps=FPS,
        clip_length=CLIP, validation=selected, records=records),indent=2)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("--old",type=Path)
    p.add_argument("--seed",type=int)
    p.add_argument("--baseline",type=Path,default=Path("build/v131-pkg"))
    args=p.parse_args()
    if args.old:
        assert mn.__version__ == "1.3.1" and Path(mn.__file__).resolve().is_relative_to(args.old.resolve())
        m,_ = teach(training((8,2)),args.seed,False)
        x,_ = clips("test")
        np.savez(args.out,saved=np.frombuffer(m.to_bytes(),np.uint8),
                 **{str(g):replay(m,x,g,"base") for g in GAPS})
    else:
        assert mn.__version__ == "1.3.2"
        evaluate(args.out,args.baseline)
