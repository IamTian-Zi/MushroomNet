"""Paired local memory study. Reuse the exact drone_v132 split and cached Sobel inputs."""
import argparse
from functools import lru_cache
from types import SimpleNamespace
from unittest.mock import patch
from concurrent.futures import ThreadPoolExecutor
from copy import copy
import json
from pathlib import Path
from time import perf_counter_ns as clock, sleep

import numpy as np

from drone_v132 import (KNOWN, N, RATE, SEEDS, counts, cv, distort, mn, read_sdd,
                        resize, sobel_features, sources, vis_frames, vis_ranges)
from mushroomnet.local import LocalPolicy, _Encoder, _Landmarks, _support
from mushroomnet.trainer import _balanced
import drone_v132 as base
from mushroomnet.stream import DualMemory, FrameProcessor, KeyframePolicy, TemporalPolicy

POLICY = LocalPolicy()
MODES = ("clean", "mask25", "mask50", "drop3")


def cache(root, manifest):
    folder = root/"points"
    folder.mkdir(exist_ok=True)
    def save(key, frames, train=False):
        if (folder/(key+".npz")).exists():
            return
        enc = _Encoder(POLICY)
        rows = {}
        with np.load(root/(key+".npz")) as f:
            for i, image in enumerate(frames):
                image = resize(image)
                for mode in (("clean",) if train else MODES[:3]):
                    frame = distort(image, mode, i)
                    np.testing.assert_array_equal(sobel_features(frame), f[mode][i])
                    rows[f"{mode}{i}"] = np.frombuffer(enc(frame).pack(), np.uint8)
        np.savez(folder/(key+".npz"), **rows)

    def one(src):
        key = src["id"]
        if key.startswith("uav"):
            for offset in (0,96):
                _, lo, hi = next(t for t in vis_ranges(root,offset) if t[0] == key)
                save(key+("_later" if offset else ""),vis_frames(root,key,lo,hi,offset))
        else:
            clips = [c for c in manifest["clips"] if c["source"] == key]
            if clips[0]["group"] == "same":
                save(key,read_sdd(root,key,30,90),True)
            for c in clips:
                save(c["clip"],read_sdd(root,key,c["start"],N))
        print("features",key,flush=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(one,manifest["inputs"]))


@lru_cache(maxsize=128)
def points(root, key):
    with np.load(root/"points"/(key+".npz")) as f:
        return {k:_Landmarks.unpack(f[k].tobytes(), POLICY) for k in f.files}


@lru_cache(maxsize=20000)
def canonical(blob):
    return blob


@lru_cache(maxsize=400000)
def support(a,b):
    return _support(_Landmarks.unpack(a,POLICY), _Landmarks.unpack(b,POLICY))


def cached_support(a,b):
    return support(canonical(a.pack()), canonical(b.pack()))


def train(root, seed, seq=None, extra=False):
    lessons = ([(f"{name}{number}",label) for name,number,label,group in sources()
                if group=="same"] if seq is None else [(x,i) for i,x in enumerate(seq)])
    body = mn.MushroomBody(output_dim=len(KNOWN) if seq is None else len(seq), seed=seed,
                           learning_rule="decay", decay_mode="time", decay=.5**.25,
                           policy=mn.RejectionPolicy(.78,.58))
    mem = DualMemory(body,policy=mn.RejectionPolicy(.20,.08),min_projection=.975,local=POLICY)
    p = FrameProcessor(mem,transform=lambda x:x,keyframes=KeyframePolicy())
    # Inject precomputed image features only during quality evaluation.
    p._local_encoder = lambda _: landmark
    samples = []
    t = 0
    for epoch in range(2):
        for key,label in lessons:
            p.reset_history()
            bank = points(root,key)
            with np.load(root/(key+".npz")) as f:
                for i,x in enumerate(f["clean"]):
                    landmark = bank[f"clean{i}"]
                    if epoch == 0:
                        samples.append(SimpleNamespace(label=label,x=x,landmark=landmark))
                    p.process(x,label=label,timestamp_ns=round(t*1e9/RATE))
                    t += 1
    if extra:
        p.reset_history()
        budget = t//4
        for index in _balanced(samples,budget,np.random.default_rng(seed)):
            item = samples[index]
            landmark = item.landmark
            p.process(item.x,label=item.label,timestamp_ns=round(t*1e9/RATE))
            t += 1
    saved = mem.to_bytes()
    clone = DualMemory.from_bytes(saved)
    assert clone.to_bytes() == saved
    return clone


EMPTY = _Landmarks.unpack(b"",POLICY)


def predictions(root, key, mode, m, features):
    clone = copy(m)
    clone._short = type(m.short).from_bytes(m.short.to_bytes())
    p = base.processor(clone, True, True)
    bank = points(root,key)
    p._local_encoder = lambda _: landmark
    pred = []
    for i,x in enumerate(features):
        landmark = (EMPTY if mode=="drop3" and 20<=i<23 else
                    bank[f"{'clean' if mode=='drop3' else mode}{i}"])
        r = p.process(x, timestamp_ns=round(i*1e9/RATE))
        pred.append(-1 if r.decision.unknown else r.decision.label)
    return np.array(pred)


def evaluate(root, out, manifest):
    rows, sizes = [], []
    def compare(fold, lessons, clips):
        for seed in SEEDS:
            ref = base.teach(root,seed,True,lessons)
            for extra in (False,True):
                m = train(root,seed,lessons,extra)
                saved = m.to_bytes()
                if not extra:
                    assert ref.short.to_bytes() == m.short.to_bytes()
                    assert ref._confirmed.rows == m._confirmed.rows
                sizes.append(dict(fold=fold,seed=seed,extra=extra,bytes=len(saved),
                                  old_bytes=len(ref.to_bytes()),confirmed=len(m._confirmed.rows),
                                  writes=int(m.short.stats()["samples_seen"])))
                for key,group,y in clips:
                    with np.load(root/(key+".npz")) as f:
                        for mode in MODES:
                            pred = predictions(root,key,mode,m,f[mode])
                            if mode=="clean":
                                original=pred
                            if mode=="drop3":
                                np.testing.assert_array_equal(original[:20],pred[:20])
                                assert (pred[20:23] == -1).all()
                            rows.append(dict(fold=fold,seed=seed,clip=key,group=group,
                                             label=y,extra=extra,condition=mode,**counts(pred,y)))
                assert saved==m.to_bytes()
            print(fold,seed,support.cache_info(),flush=True)
        (out/"local.json").write_text(json.dumps(dict(
            version=mn.__version__, sizes=sizes,records=rows),separators=(",",":"))+"\n")
    out.mkdir(parents=True,exist_ok=True)
    # Cache only pure geometry computations. Live timings never use this patch.
    with patch("mushroomnet.dual._support",cached_support):
        compare(-1,None,[(c["clip"],c["group"],c["label"]) for c in manifest["clips"]])
        keys = [name for name,_,_ in vis_ranges(root)]
        for fold in range(len(keys)):
            seq=(keys[fold:]+keys[:fold])[:3]
            compare(fold,seq,[(k+"_later","known" if k in seq else "other",
                                seq.index(k) if k in seq else -1) for k in keys])


def summary(out):
    """Aggregate raw counts with the previous two-pass study as a frozen control."""
    from collections import defaultdict
    rows = defaultdict(list)
    local = json.loads((out/"local.json").read_text())
    main = json.loads((out/"drone.json").read_text())
    follow = json.loads((out/"drone_followup.json").read_text())
    info = {c["clip"]:c for c in main["source"]["clips"]}
    closest = sorted((k for k,c in info.items() if c["group"]=="campus"),
                     key=lambda k: info[k]["similarity"])[-8:]

    def append(mode, row, group, key):
        if row["condition"] not in MODES:
            return
        groups = [group]
        if key in closest:
            groups.append("similar")
        if group == "cross":
            groups.append(info[key]["source"])
        if group == "known":
            groups.append(key.removesuffix("_later"))
        for g in groups:
            rows[g,row["condition"],mode].append(row)

    for r in main["records"]:
        if r["model"]=="refined":
            append("base",r,info[r["clip"]]["group"],r["clip"])
    for r in follow["records"]:
        if r["model"]=="refined":
            append("base",r,"known" if r["label"]>=0 else "other",r["id"])
    for r in local["records"]:
        append("replay" if r["extra"] else "local",r,r["group"],r["clip"])
    result = {}
    for (g,condition,mode),records in rows.items():
        assert len(records)==len(rows[g,condition,"base"])
        sums = {k:sum(r[k] for r in records) for k in
                ("correct","accepted","wrong","hit","any_accept","during","first_after","post_correct")}
        result.setdefault(g,{}).setdefault(condition,{})[mode] = dict(
            frames=N*len(records),clips=len(records),**sums)
    for group in result.values():
        for metrics in group.values():
            assert set(metrics)=={"base","local","replay"}
    (out/"local_summary.json").write_text(json.dumps(result,indent=2)+"\n")
    return result


def timing(root,out,manifest):
    mem = train(root, SEEDS[0])
    ref = base.teach(root,SEEDS[0],True)
    parts = {k:(lo,hi) for k,lo,hi in vis_ranges(root)}
    from collections import defaultdict
    times = defaultdict(list)
    seen = set()
    quality = json.loads((out/"local.json").read_text())["records"]
    lookup = {(r["clip"],r["condition"]):r for r in quality if r["seed"]==SEEDS[0]
              and r["fold"]==-1 and not r["extra"]}
    matched = 0
    for c in manifest["clips"]:
        key = c["source"]
        if key in seen:
            continue
        seen.add(key)
        vis = key in parts
        dataset = "vis" if vis else "sdd"
        # Seek MP4s before the timed loop, as in the original measurement.
        cap = None
        if vis:
            stream = vis_frames(root,key,*parts[key])
        else:
            cap = cv.VideoCapture(str(root/(key+".mp4")))
            assert cap.set(cv.CAP_PROP_POS_FRAMES,c["start"])
        frames, live = [], []
        p = base.processor(DualMemory.from_bytes(mem.to_bytes()),True)
        start = clock()
        for i in range(N):
            stamp = round(i*1e9/RATE)
            due = start+stamp
            wait = due-clock()
            if wait>0:
                sleep(wait/1e9)
            begin = clock()
            if vis:
                raw = next(stream)
            else:
                ok,raw = cap.read()
                assert ok
            image = resize(raw)
            r = p.process(image,timestamp_ns=stamp)
            end = clock()
            times[dataset+"_read"].append(end-begin)
            times[dataset+"_scheduled"].append(end-due)
            frames.append(image)
            live.append(-1 if r.decision.unknown else r.decision.label)
        if cap is not None:
            cap.release()
        with np.load(root/(c["clip"]+".npz")) as f:
            for k,mode in enumerate(MODES):
                images = [distort(x,mode,i) for i,x in enumerate(frames)]
                for local in ((True,False) if (len(seen)+k)%2 else (False,True)):
                    model = mem if local else ref
                    p = base.processor(DualMemory.from_bytes(model.to_bytes()), True)
                    pred = []
                    for i,frame in enumerate(images):
                        stamp = round(i*1e9/RATE)
                        t = clock()
                        r = p.process(frame,timestamp_ns=stamp)
                        elapsed = clock()-t
                        name = "local" if local else "base"
                        times[name+"_"+mode].append(elapsed)
                        if mode == "clean":
                            times[name+"_"+c["group"]].append(elapsed)
                        pred.append(-1 if r.decision.unknown else r.decision.label)
                    if local:
                        expected = predictions(root,c["clip"],mode,model,f[mode])
                        row = lookup[c["clip"],mode]
                        assert all(v==row[k] for k,v in counts(expected,c["label"]).items())
                        if mode=="clean":
                            np.testing.assert_array_equal(live,pred)
                    else:
                        expected = base.replay(ref, True, f[mode])
                    np.testing.assert_array_equal(pred,expected)
                    matched += N
        print(key,"exact",flush=True)
    stats = {k:dict(n=len(v), ms=(np.percentile(v,[50,95,99])/1e6).tolist(),
                    over_period=int((np.array(v)>1e9/RATE).sum())) for k,v in times.items()}
    result = dict(exact_pairs=matched, percentiles=[50,95,99], stats=stats, ns=times)
    (out/"local_latency.json").write_text(json.dumps(result,separators=(",",":"))+"\n")


def isolated(root,out,manifest):
    """Short, interleaved, raw-image-only check after installation and other work."""
    models = [base.teach(root,SEEDS[0],True),train(root,SEEDS[0])]
    parts = {k:(lo,hi) for k,lo,hi in vis_ranges(root)}
    runs = {}
    for c in manifest["clips"]:
        key = c["source"]
        if key in runs:
            continue
        if key in parts:
            from itertools import islice
            source = islice(vis_frames(root,key,*parts[key]),12)
        else:
            source = read_sdd(root,key,c["start"],12)
        images = [resize(x) for x in source]
        times = [[],[]]
        proc = [base.processor(DualMemory.from_bytes(m.to_bytes()),True) for m in models]
        for i,image in enumerate(images):
            stamp = round(i*1e9/RATE)
            for j in ((0,1) if i%2 else (1,0)):
                t = clock()
                proc[j].process(image, timestamp_ns=stamp)
                times[j].append(clock()-t)
        runs[key] = times
    ms = [np.percentile(np.concatenate([v[i] for v in runs.values()]),[50,95,99])/1e6
          for i in (0,1)]
    result = dict(order=["base","local"], percentiles=[50,95,99],
                  ms=[x.tolist() for x in ms], ns=runs)
    print(result["ms"])
    (out/"local_isolated.json").write_text(json.dumps(result)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache",type=Path,default=Path("build/flight132"))
    parser.add_argument("--out",type=Path,default=Path("results/v1.3.2"))
    parser.add_argument("--prepare",action="store_true")
    parser.add_argument("--evaluate",action="store_true")
    parser.add_argument("--timing",action="store_true")
    parser.add_argument("--isolated",action="store_true")
    args=parser.parse_args()
    manifest=json.loads((args.cache/"manifest.json").read_text())
    if args.prepare:
        cache(args.cache,manifest)
    if args.evaluate:
        evaluate(args.cache,args.out,manifest)
        summary(args.out)
    if args.timing:
        timing(args.cache,args.out,manifest)
    if args.isolated:
        isolated(args.cache,args.out,manifest)

