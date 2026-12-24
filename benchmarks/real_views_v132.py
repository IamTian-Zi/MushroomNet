"""Real teaching views, shared footprint matching, and paced video delivery (v1.3.2)."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from dataclasses import replace
from functools import lru_cache
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

import demand_v132 as prior
import drone_v132 as base
from local_v132 import points, MODES, POLICY
from mushroomnet.local import _support, _Landmarks
from mushroomnet.stream import DualMemory, TemporalPolicy, VideoStream

CONFIGS = ("prior", "overlap", "views", "joint")


def write(path, data):
    path.write_text(json.dumps(data, separators=(",", ":"))+"\n")


@lru_cache(maxsize=120000)
def pair(a, b):
    return _support(_Landmarks.unpack(a, POLICY), _Landmarks.unpack(b, POLICY), overlap=True)


def cached(a, b, *, overlap=False):
    if len(b.xy) > POLICY.max_points:
        assert not overlap
        return prior.cached(a,b)
    scores = pair(prior.packed(a.pack()), prior.packed(b.pack()))
    return scores if overlap else scores[0]


def prepare(root):
    folder = root/"real"
    folder.mkdir(exist_ok=True)
    names = [k for k,_,_ in base.vis_ranges(root)]
    sizes = {}
    for fold in range(-1,7):
        seq = None if fold < 0 else (names[fold:]+names[:fold])[:3]
        for seed in base.SEEDS:
            model = prior.model_for(root/"demand",fold,seed,"both")
            model._views = {}
            before = model.short.to_bytes()
            sizes[f"{fold}_{seed}"] = [len(model.to_bytes())]
            model._local = replace(model.local, views_per_label=2, match_overlap=True)
            for key,y in prior.lessons(root,seq):
                data = np.load(root/"demand"/(key+".npy"),mmap_mode="r")
                for index in ([45] if seq is None else [12,36]):
                    assert model.teach_view(data[index], y, view_id=f"{key}-{index}", group=key)
            assert model.view_count == 2*model.short.output_dim and before == model.short.to_bytes()
            blob = model.to_bytes()
            sizes[f"{fold}_{seed}"].append(len(blob))
            assert DualMemory.from_bytes(blob).to_bytes() == blob
            (folder/f"{fold}_{seed}.mnd").write_bytes(blob)
    return sizes


@lru_cache(maxsize=32)
def loaded(folder,fold,seed):
    return DualMemory.load(folder/f"{fold}_{seed}.mnd")


def model_for(folder,fold,seed,config):
    orig = loaded(folder,fold,seed)
    m = copy(orig)
    m._short = type(m.short).from_bytes(m.short.to_bytes())
    if config not in ("views","joint"):
        m._views = {}
    m._local = replace(m.local,match_overlap=config in ("overlap","joint"))
    return m


def evaluate(task):
    root,folder,key,groups = task
    rows = []
    bank = points(root,key)
    with np.load(root/(key+".npz")) as f, patch("mushroomnet.dual._support",cached):
        for mode in MODES:
            features = f[mode]
            for fold,group,y in groups:
                for seed in base.SEEDS:
                    for config in CONFIGS:
                        model = model_for(folder,fold,seed,config)
                        pred,_ = prior.run_one(model,bank,mode,features)
                        if config == "prior":
                            ref = pred
                        if mode == "drop3":
                            assert np.all(pred[20:23] == -1)
                        rows.append(dict(clip=key,seed=seed,fold=fold,group=group,label=y,
                            condition=mode,config=config,pred=pred.tolist(),
                            gained=int(((pred==y)&(ref!=y)).sum()) if y>=0 else 0,
                            lost=int(((pred!=y)&(ref==y)).sum()) if y>=0 else 0,
                            **base.counts(pred,y)))
    return rows


def quality(root,out,manifest,workers):
    sizes = prepare(root)
    baseline = {(r["clip"],r["seed"],r["fold"],r["condition"]):r
                for r in json.loads((out/"demand.json").read_text()) if r["config"]=="both"}
    rows = []
    tasks = prior.tasks(root,root/"real",manifest)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i,batch in enumerate(pool.map(evaluate,tasks)):
            for r in batch:
                if r["config"] == "prior":
                    ref = baseline.pop((r["clip"],r["seed"],r["fold"],r["condition"]))
                    for k in ("correct","accepted","wrong","first","during","first_after","post_correct"):
                        assert ref[k] == r[k], (k,r,ref)
            rows.extend(batch)
            print("quality",i+1,len(rows),flush=True)
    assert not baseline
    write(out/"real_views.json", rows)
    stats = {}
    for r in rows:
        row = stats.setdefault(r["group"],{}).setdefault(r["condition"],{}).setdefault(
            r["config"],dict(frames=0,correct=0,accepted=0,wrong=0,gained=0,lost=0))
        for k in row:
            row[k] += base.N if k=="frames" else r[k]
    write(out/"real_summary.json",dict(sizes=sizes,stats=stats))

def rotate(root,out,manifest):
    """No earlier model: hold out each of three recordings once, including its entire timeline."""
    from mushroomnet.stream import LocalPolicy
    images = {}
    for name, numbers in base.KNOWN.items():
        for num in numbers:
            key = name+str(num)
            images[key] = base.resize(next(base.read_sdd(root,key,75,1)))
    rows = []
    with patch("mushroomnet.dual._support",cached):
        for held in range(3):
            heldout = {name+str(nums[held]):y for y,(name,nums) in enumerate(base.KNOWN.items())}
            lessons = [[name+str(nums[(held+j)%3]) for name,nums in base.KNOWN.items()]
                       for j in (1,2)]
            for count, overlap in ((1,False),(2,False),(1,True),(2,True)):
                model = DualMemory(base.mn.MushroomBody(output_dim=4,seed=123,learning_rule="decay",
                    decay_mode="time",decay=.5**.25),local=LocalPolicy(views_per_label=2,
                    match_overlap=overlap))
                for keys in lessons[:count]:
                    for y,key in enumerate(keys):
                        assert key not in heldout
                        assert model.teach_view(images[key],y,view_id=key)
                blob = model.to_bytes()
                for clip in manifest["clips"]:
                    if clip["source"] not in heldout:
                        continue
                    key = clip["clip"]
                    with np.load(root/(key+".npz")) as f:
                        pred,_ = prior.run_one(DualMemory.from_bytes(blob),points(root,key),
                                               "clean",f["clean"])
                    rows.append(dict(held=held,lessons=lessons[:count],clip=key,
                        views=count,overlap=overlap,**base.counts(pred,heldout[clip["source"]])))
            print("rotation",held,len(rows),flush=True)
    write(out/"real_rotation.json",rows)

def compressed(root,name,lo,hi):
    """Read the same ZIP members as vis_frames, retaining compressed bytes for workers."""
    import struct
    import zipfile
    path = root/(name+".bin")
    assert path.stat().st_size == hi-lo+1
    with path.open("rb") as f, zipfile.ZipFile(root/"vdir.bin") as z:
        for k in range(1,base.N+1):
            key = f"VisDrone2019-MOT-val/sequences/{name}/{k:07}.jpg"
            info = z.getinfo(key)
            f.seek(info.header_offset+base.START-lo)
            head = f.read(30)
            assert head[:4]==b"PK\x03\x04" and info.compress_type==zipfile.ZIP_DEFLATED
            n,extra = struct.unpack_from("<HH",head,26)
            assert f.read(n).decode()==key
            f.read(extra)
            yield struct.pack("<II", info.file_size,info.CRC) + f.read(info.compress_size)


def jpeg(packet):
    import struct
    import zlib
    data = zlib.decompress(packet[8:],-15)
    assert (len(data),zlib.crc32(data)) == struct.unpack_from("<II",packet)
    return base.resize(base.cv.imdecode(np.frombuffer(data,np.uint8),base.cv.IMREAD_COLOR))


def sdd_frames(cap):
    for _ in range(base.N):
        ok, frame = cap.read()
        assert ok
        yield frame


def check_retained(root, key, config, indices):
    # VideoStream advances time from the origin even if the first input was overwritten.
    m = model_for(root/"real",-1,123,config)
    p = base.processor(m,True,True)
    p._local_encoder = lambda _: landmark
    bank = points(root,key)
    labels = []
    with np.load(root/(key+".npz")) as f:
        x = f["clean"]
        for i in indices:
            stamp = round(i*1e9/base.RATE)
            landmark = bank[f"clean{i}"]
            r = p._process(i,0,0,0,x[i],0,stamp,None,None,stamp)
            labels.append(-1 if r.decision.unknown else r.decision.label)
    return labels, m.to_bytes()


def timing(root,out,manifest):
    vis = {k:(lo,hi) for k,lo,hi in base.vis_ranges(root)}
    earlier = {(r["clip"],r["config"]):r["pred"] for r in
               json.loads((out/"real_views.json").read_text())
               if r["seed"]==123 and r["fold"]==-1 and r["condition"]=="clean"}
    rows = []
    seen = set()
    modes = ["prior_sync","joint_sync","joint_fifo","joint_latest"]
    for c in manifest["clips"]:
        key = c["source"]
        if key in seen:
            continue
        seen.add(key)
        dataset = "vis" if key in vis else "sdd"
        first = len(seen)%len(modes)
        for name in modes[first:]+modes[:first]:
            config, kind = name.split("_")
            options = dict(latest=kind=="latest")
            if kind == "fifo":
                options.update(prefetch=3,decode_workers=2 if key in vis else 1)
            model = model_for(root/"real",-1,123,config)
            cap = None
            if key in vis:
                source = compressed(root,key,*vis[key])
                decoder = jpeg
            else:
                cap = base.cv.VideoCapture(str(root/(key+".mp4")))
                assert cap.set(base.cv.CAP_PROP_POS_FRAMES,c["start"])
                source = sdd_frames(cap)
                decoder = base.resize
            indices, labels, ns = [], [], []
            try:
                with VideoStream(model,source,fps=base.RATE,temporal=TemporalPolicy(2,max_misses=2),
                                 decoder=decoder,**options) as stream:
                    for r in stream:
                        indices.append(r.index)
                        labels.append(-1 if r.decision.unknown else r.decision.label)
                        ns.append([r.finished_ns-r.scheduled_ns,r.finished_ns-r.started_ns,
                                   r.ready_ns-r.read_started_ns])
            finally:
                if cap is not None:
                    cap.release()
            assert stream.received==base.N==stream.processed+stream.dropped
            assert indices==sorted(set(indices)) and indices[-1]==base.N-1
            ref = earlier[c["clip"],config]
            if stream.dropped:
                expected,blob = check_retained(root,c["clip"],config,indices)
                assert expected==labels and blob==model.to_bytes()
            else:
                assert labels == ref
            y = c["label"]
            rows.append(dict(clip=c["clip"],group=c["group"],dataset=dataset,mode=name,
                label=y,indices=indices,labels=labels,ns=ns,dropped=stream.dropped,
                changed=sum(ref[i]!=v for i,v in zip(indices,labels)),
                correct=sum(v==y and y>=0 for v in labels),wrong=sum(v>=0 and v!=y for v in labels)))
        print("timing",key,len(rows),flush=True)
        write(root/"real"/"partial.json",rows)
    stats = {}
    for dataset in ("sdd","vis"):
        stats[dataset] = {}
        for mode in modes:
            group = [r for r in rows if r["dataset"]==dataset and r["mode"]==mode]
            times = np.array([t for r in group for t in r["ns"]])/1e6
            stats[dataset][mode] = dict(inputs=len(group)*base.N,processed=len(times),
                ms=np.percentile(times,[50,95,99],axis=0).T.tolist(),
                over=int((times[:,0] > 1000/base.RATE).sum()),
                **{k:sum(r[k] for r in group) for k in ("correct","wrong","dropped","changed")})
    write(out/"real_latency.json",dict(stats=stats,rows=rows))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("build/flight132"))
    parser.add_argument("--out", type=Path, default=Path("results/v1.3.2"))
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--quality", action="store_true")
    parser.add_argument("--rotate", action="store_true")
    parser.add_argument("--timing", action="store_true")
    args = parser.parse_args()
    manifest = json.loads((args.cache/"manifest.json").read_text())
    if args.quality:
        quality(args.cache,args.out,manifest,args.workers)
    if args.rotate:
        rotate(args.cache,args.out,manifest)
    if args.timing:
        timing(args.cache,args.out,manifest)
