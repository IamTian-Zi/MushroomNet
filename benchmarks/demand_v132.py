"""Fixed, paired 2x2 ablation on the v1.3.2 real-video regression set."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from dataclasses import replace
from functools import lru_cache
import json
from pathlib import Path
from types import SimpleNamespace
from time import perf_counter_ns as clock, sleep
from unittest.mock import patch

import numpy as np

import drone_v132 as base
import local_v132 as previous
from drone_v132 import N, RATE, SEEDS, cv, counts, resize, read_sdd, vis_ranges, vis_frames, distort
from local_v132 import MODES, POLICY, EMPTY, points
from mushroomnet.local import _Encoder, _Landmarks, _support
from mushroomnet.trainer import _balanced
from mushroomnet.stream import DualMemory, FrameProcessor, KeyframePolicy, TemporalPolicy

CONFIGS = ("always", "demand", "views", "both", "fast")


def lessons(root, seq):
    return ([(f"{name}{number}", label) for name,number,label,group in base.sources()
             if group=="same"] if seq is None else [(key,i) for i,key in enumerate(seq)])


@lru_cache(maxsize=15000)
def packed(blob):
    return blob


@lru_cache(maxsize=180000)
def match(a, b):
    return _support(_Landmarks.unpack(a,POLICY),_Landmarks.unpack(b,replace(POLICY,multiview=True)))


def cached(a,b):
    return match(packed(a.pack()),packed(b.pack()))


def train(root, folder, seq, seed, fold, extra=False):
    """Extract only training images. No test frame can become a template."""
    import mushroomnet as mn
    body = mn.MushroomBody(output_dim=4 if seq is None else len(seq), seed=seed,
                           learning_rule="decay", decay_mode="time", decay=.5**.25,
                           policy=mn.RejectionPolicy(.78,.58))
    mem = DualMemory(body,policy=mn.RejectionPolicy(.20,.08),min_projection=.975,
                     local=replace(POLICY,multiview=True))
    p = FrameProcessor(mem,transform=lambda x:x,keyframes=KeyframePolicy())
    real = p._local_encoder
    # The input is the cached Sobel row. Restore the original image for
    # perspective augmentation only when the processor commits a template.
    class TeachingEncoder:
        def __call__(self, x):
            return original
        def reinforce(self,x,landmarks):
            assert original is landmarks
            frame = images[index]
            assert real(frame).pack() == landmarks.pack()
            return real.reinforce(frame,landmarks)
    p._local_encoder = TeachingEncoder()
    t = 0
    for epoch in range(2):
        for key,label in lessons(root,seq):
            p.reset_history()
            bank = points(root,key)
            images = np.load(folder/(key+".npy"),mmap_mode="r")
            with np.load(root/(key+".npz")) as f:
                for index,x in enumerate(f["clean"]):
                    original = bank[f"clean{index}"]
                    p.process(x,label=label,timestamp_ns=round(t*1e9/RATE))
                    t += 1
    if extra:
        # Match the previous 25% replay study exactly, including elapsed time.
        pool = []
        media = {}
        for key,label in lessons(root,seq):
            media[key] = np.load(folder/(key+".npy"),mmap_mode="r")
            with np.load(root/(key+".npz")) as f:
                for i,x in enumerate(f["clean"]):
                    pool.append(SimpleNamespace(key=key,label=label,i=i,x=x))
        p.reset_history()
        for j in _balanced(pool,t//4,np.random.default_rng(seed)):
            item = pool[j]
            index,images = item.i,media[item.key]
            original = points(root,item.key)[f"clean{index}"]
            p.process(item.x,label=item.label,timestamp_ns=round(t*1e9/RATE))
            t += 1
    standard = previous.train(root,seed,seq,extra)
    assert mem.short.to_bytes()==standard.short.to_bytes()
    # Loading compacts the internal IDs of evicted and refreshed patterns.
    mem=DualMemory.from_bytes(mem.to_bytes())
    assert mem._confirmed.rows==standard._confirmed.rows
    for i, v in standard._landmarks.items():
        np.testing.assert_array_equal(mem._landmarks[i].xy[:len(v.xy)],v.xy)
        np.testing.assert_array_equal(mem._landmarks[i].descriptors[:len(v.xy)],v.descriptors)
    for kind,model in (("always",standard),("views",mem)):
        data = model.to_bytes()
        assert data == DualMemory.from_bytes(data).to_bytes()
        target = folder/"replay" if extra else folder
        target.mkdir(parents=True,exist_ok=True)
        (target/f"{fold}_{seed}_{kind}.mnd").write_bytes(data)


def prepare(root,folder):
    folder.mkdir(parents=True,exist_ok=True)
    for key,_ in lessons(root,None):
        images=np.stack([resize(x) for x in read_sdd(root,key,30,90)])
        np.save(folder/(key+".npy"),images)
    names = []
    for key,lo,hi in vis_ranges(root):
        names.append(key)
        np.save(folder/(key+".npy"),np.stack([resize(x) for x in vis_frames(root,key,lo,hi)]))
    with patch("mushroomnet.dual._support",cached):
        for fold in range(-1,7):
            seq = None if fold<0 else (names[fold:]+names[:fold])[:3]
            for seed in SEEDS:
                train(root,folder,seq,seed,fold)
                print("trained",fold,seed,flush=True)


@lru_cache(maxsize=64)
def fitted(folder,fold,seed,views):
    path = folder/f"{fold}_{seed}_{'views' if views else 'always'}.mnd"
    return DualMemory.from_bytes(path.read_bytes())


def model_for(folder,fold,seed,config,pilot=False):
    model=copy(fitted(folder,fold,seed,config in ("views","both","fast")))
    model._short=type(model.short).from_bytes(model.short.to_bytes())
    model._local=replace(model.local,on_demand=config in ("demand","both","fast"),
                         retry_frames=3 if pilot or config=="fast" else 0)
    if pilot and model.local.multiview:
        # Reproduce the initial, unguarded descriptor pool without changing the library.
        model._originals=model._landmarks
    return model


def run_one(model,bank,mode,features):
    p=base.processor(model,True,True)
    p._local_encoder=lambda _: landmark
    reasons=Counter()
    pred=[]
    for i,x in enumerate(features):
        landmark = (EMPTY if mode=="drop3" and 20<=i<23 else
                    bank[f"{'clean' if mode=='drop3' else mode}{i}"])
        result=p.process(x,timestamp_ns=round(i*1e9/RATE))
        reasons[result.local_reason]+=1
        pred.append(-1 if result.decision.unknown else result.decision.label)
    return np.array(pred),dict(reasons)


def evaluate_clip(task):
    root,folder,key,groups,pilot=task
    bank=points(root,key)
    records=[]
    with np.load(root/(key+".npz")) as f, patch("mushroomnet.dual._support",cached):
        for mode in MODES:
            features=f[mode]
            for fold,group,y in groups:
                for seed in SEEDS:
                    labels={}
                    for config in (CONFIGS[:-1] if pilot else CONFIGS):
                        m=model_for(folder,fold,seed,config,pilot)
                        pred,reasons=run_one(m,bank,mode,features)
                        labels[config]=pred
                        if mode=="drop3":
                            assert (pred[20:23]==-1).all()
                        ref=labels["views" if config in ("both","fast") else "always"]
                        records.append(dict(clip=key,seed=seed,fold=fold,group=group,label=y,
                            condition=mode,config=config,reasons=reasons,
                            changed=int((pred!=ref).sum()),recovered=int(((pred==y)&(ref!=y)).sum()),
                            lost=int(((pred!=y)&(ref==y)).sum()),**counts(pred,y)))
    return records


def tasks(root,folder,manifest):
    for c in manifest["clips"]:
        yield root,folder,c["clip"],[(-1,c["group"],c["label"])]
    keys=[k for k,lo,hi in vis_ranges(root)]
    for key in keys:
        groups=[]
        for fold in range(len(keys)):
            seq=(keys[fold:]+keys[:fold])[:3]
            groups.append((fold,"known" if key in seq else "other",
                           seq.index(key) if key in seq else -1))
        yield root,folder,key+"_later",groups


def evaluate(root, folder, out, manifest, workers, pilot=False):
    prev=json.loads((out/"local.json").read_text())
    lookup={(r["clip"],r["seed"],r["fold"],r["condition"]):r
            for r in prev["records"] if not r["extra"]}
    rows=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs=((*task,pilot) for task in tasks(root,folder,manifest))
        for i, batch in enumerate(pool.map(evaluate_clip,jobs)):
            for r in batch:
                if r["config"]=="always":
                    ref=lookup[r["clip"],r["seed"],r["fold"],r["condition"]]
                    for name in ("correct","accepted","hit","any_accept","wrong","first","during","first_after","post_correct"):
                        assert r[name]==ref[name], (r,name,ref)
            rows.extend(batch)
            if i%5==0 or i>=66:
                print("window",i+1,len(rows),flush=True)
                (folder/"partial.json").write_text(json.dumps(rows,separators=(",",":")))
    assert len(rows)==(4 if pilot else len(CONFIGS))*len(lookup)
    results=defaultdict(list)
    for r in rows:
        results[r["group"],r["condition"],r["config"]].append(r)
    summary={}
    for (group,condition,config),items in results.items():
        counts1={k:sum(r[k] for r in items) for k in
                ("correct","accepted","wrong","hit","any_accept","changed","recovered","lost","during","first_after")}
        reasons=sum((Counter(r["reasons"]) for r in items),Counter())
        summary.setdefault(group,{}).setdefault(condition,{})[config]=dict(
            frames=len(items)*N,clips=len(items),reasons=dict(reasons),**counts1)
    target="demand_pilot.json" if pilot else "demand_summary.json"
    (out/target).write_text(json.dumps(summary,indent=2)+"\n")
    if not pilot:
        (out/"demand.json").write_text(json.dumps(rows,separators=(",",":"))+"\n")


def replay_ablation(root,folder,out,manifest):
    history=json.loads((out/"local.json").read_text())
    control={(r["clip"],r["seed"]):r for r in history["records"]
             if r["fold"]==-1 and r["condition"]=="clean" and r["extra"]}
    rows=[]
    with patch("mushroomnet.dual._support",cached):
        for seed in SEEDS:
            train(root,folder,None,seed,-1,True)
        for c in manifest["clips"]:
            if c["group"] not in ("cross","campus"):
                continue
            key=c["clip"]
            bank=points(root,key)
            with np.load(root/(key+".npz")) as f:
                features=f["clean"]
            for seed in SEEDS:
                for name in ("always","both"):
                    m=model_for(folder/"replay",-1,seed,name)
                    pred,reasons=run_one(m,bank,"clean",features)
                    scores=counts(pred,c["label"])
                    if name=="always":
                        assert all(control[key,seed][k]==v for k,v in scores.items())
                    rows.append(dict(clip=key,seed=seed,config=name,group=c["group"],
                                     reasons=reasons,**scores))
            print(key,flush=True)
    (out/"demand_replay.json").write_text(json.dumps(rows,indent=2)+"\n")


def timing(root,folder,out,manifest):
    # No feature or match memoization on the timed path. Pair on each physical frame.
    parts={k:(lo,hi) for k,lo,hi in vis_ranges(root)}
    seen=set()
    times=defaultdict(list)
    checks=0
    totals=Counter()
    clips=[]
    for c in manifest["clips"]:
        key=c["source"]
        if key in seen:
            continue
        seen.add(key)
        dataset="vis" if key in parts else "sdd"
        cap=None
        if dataset=="vis":
            stream=vis_frames(root,key,*parts[key])
        else:
            cap=cv.VideoCapture(str(root/(key+".mp4")))
            assert cap.set(cv.CAP_PROP_POS_FRAMES,c["start"])
        frames=[]
        live=[]
        p=base.processor(model_for(folder,-1,123,"both"),True)
        t0=clock()
        for i in range(N):
            stamp=round(i*1e9/RATE)
            due=t0+stamp
            wait=due-clock()
            if wait>0:
                sleep(wait/1e9)
            begin=clock()
            if cap is None:
                raw=next(stream)
            else:
                ok,raw=cap.read()
                assert ok
            frame=resize(raw)
            r=p.process(frame,timestamp_ns=stamp)
            end=clock()
            live.append(-1 if r.decision.unknown else r.decision.label)
            times[dataset+"_read"].append(end-begin)
            times[dataset+"_scheduled"].append(end-due)
            frames.append(frame)
        if cap is not None:
            cap.release()
        bank=points(root,c["clip"])
        with np.load(root/(c["clip"]+".npz")) as f:
            for mode in MODES[:3]:
                count=N if mode=="clean" else 12
                procs={k:base.processor(model_for(folder,-1,123,k),True) for k in CONFIGS}
                labels=defaultdict(list)
                route=defaultdict(list)
                for i,image in enumerate(frames[:count]):
                    frame=distort(image,mode,i)
                    stamp=round(i*1e9/RATE)
                    start=(i+len(seen))%len(CONFIGS)
                    for k in CONFIGS[start:]+CONFIGS[:start]:
                        p=procs[k]
                        begin=clock()
                        r=p.process(frame,timestamp_ns=stamp)
                        elapsed=clock()-begin
                        times[k+"_"+mode].append(elapsed)
                        if mode=="clean":
                            times[k+"_"+c["group"]].append(elapsed)
                        labels[k].append(-1 if r.decision.unknown else r.decision.label)
                        route[k].append(r.local_reason)
                for k in CONFIGS:
                    m=model_for(folder,-1,123,k)
                    with patch("mushroomnet.dual._support",cached):
                        expected,reasons=run_one(m,bank,mode,f[mode][:count])
                    np.testing.assert_array_equal(labels[k],expected)
                    assert Counter(route[k])==reasons
                    if k=="both" and mode=="clean":
                        np.testing.assert_array_equal(labels[k],live)
                    checks+=count
                    totals[k+"_"+mode]+=route[k].count("matched")
        clips.append(key)
        print(key,"exact",checks,flush=True)
    stats={key:dict(n=len(v),ms=(np.percentile(v,[50,95,99])/1e6).tolist(),
                    over=int((np.array(v)>1e9/RATE).sum())) for key,v in times.items()}
    (out/"demand_latency.json").write_text(json.dumps(dict(
        matched=totals,clips=clips,checked=checks,percentiles=[50,95,99],
        stats=stats,ns=times),separators=(",",":"))+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache",type=Path,default=Path("build/flight132"))
    parser.add_argument("--out",type=Path,default=Path("results/v1.3.2"))
    parser.add_argument("--prepare",action="store_true")
    parser.add_argument("--evaluate",action="store_true")
    parser.add_argument("--pilot",action="store_true")
    parser.add_argument("--replay",action="store_true")
    parser.add_argument("--timing",action="store_true")
    parser.add_argument("--workers",type=int,default=2)
    args=parser.parse_args()
    folder=args.cache/"demand"
    manifest=json.loads((args.cache/"manifest.json").read_text())
    if args.prepare:
        prepare(args.cache,folder)
    if args.evaluate:
        evaluate(args.cache,folder,args.out,manifest,args.workers,args.pilot)
    if args.timing:
        timing(args.cache,folder,args.out,manifest)
    if args.replay:
        replay_ablation(args.cache,folder,args.out,manifest)
