"""Real SDD and VisDrone-MOT sequences. No footage or model weights in results."""
import argparse
from collections import defaultdict
from copy import copy
import hashlib
import json
import platform
from pathlib import Path
import subprocess
import time
import zipfile

import cv2 as cv
import numpy as np

import mushroomnet as mn
from mushroomnet.stream import (DualMemory, FrameProcessor, KeyframePolicy,
                                TemporalPolicy, sobel_features)

SDD = "https://api.kaggle.com/v1/datasets/download/aryashah2k/stanford-drone-dataset/"
VIS = "https://huggingface.co/datasets/vanthanh/VisDrone2019-MOT/resolve/main/VisDrone2019-MOT-val.zip"
START, END = 1601988545, 1602397758
# Each row contains two teaching recordings and an independent test recording.
KNOWN = {"bookstore": (1, 3, 2), "coupa": (1, 3, 2),
         "deathCircle": (0, 3, 1), "gates": (0, 2, 1)}
NOVEL = ("hyang", "little", "nexus", "quad")
SEEDS = (123, 456, 789)
N = 48
RATE = 29.97
SIZE = (640, 360)
CONDITIONS = ("clean", "dark", "bright", "blur17", "blur41", "mask25", "mask50", "drop3")
cv.setNumThreads(1)


def download(path, url, span=None):
    if path.exists():
        return
    tmp = path.with_suffix(".part")
    args = ["curl", "-fLsS", "--retry", "2", "--max-time", "180"]
    if span:
        args += ["-r", f"{span[0]}-{span[1]}", "--max-filesize", str(span[1]-span[0]+1)]
    subprocess.run(args + ["-o", str(tmp), url], check=True)
    if span and tmp.stat().st_size != span[1]-span[0]+1:
        raise ValueError("unexpected range length")
    tmp.replace(path)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def vis_ranges(root, offset=0):
    # Use only the central directory and leading frames. Validate each extracted frame against its CRC.
    with zipfile.ZipFile(root/"vdir.bin") as z:
        groups = defaultdict(list)
        for item in z.infolist():
            if item.filename.endswith(".jpg"):
                groups[item.filename.split("/")[-2]].append(item)
        assert len(groups) == 7
        for name, files in groups.items():
            assert [Path(i.filename).stem for i in files[offset:offset+N]] == [
                f"{i:07}" for i in range(offset+1,offset+N+1)]
            yield name, files[offset].header_offset+START, files[offset+N].header_offset+START-1


def sources():
    for label, (name, numbers) in enumerate(KNOWN.items()):
        for i, number in enumerate(numbers):
            yield name, number, label, "same" if i < 2 else "cross"
    for name in NOVEL:
        for number in (0, 1):
            yield name, number, -1, "campus"


def fetch(root):
    root.mkdir(exist_ok=True, parents=True)
    for name, number, _, _ in sources():
        download(root/f"{name}{number}.zip", SDD+f"video%2F{name}%2Fvideo{number}%2Fvideo.mp4")
    download(root/"vdir.bin", VIS, (START, END))
    for name, lo, hi in vis_ranges(root):
        download(root/(name+".bin"), VIS, (lo, hi))
    for name, lo, hi in vis_ranges(root, 96):
        download(root/(name+"_later.bin"), VIS, (lo, hi))


def vis_frames(root, name, lo, hi, offset=0):
    part = root/(name+("_later" if offset else "")+".bin")
    assert part.stat().st_size == hi-lo+1
    # Map each member's original offset into the downloaded byte range.
    import struct
    import zlib
    with part.open("rb") as f, zipfile.ZipFile(root/"vdir.bin") as z:
        for k in range(offset+1, offset+N+1):
            path = f"VisDrone2019-MOT-val/sequences/{name}/{k:07}.jpg"
            entry = z.getinfo(path)
            f.seek(entry.header_offset+START-lo)
            header = f.read(30)
            assert header[:4] == b"PK\x03\x04" and entry.compress_type == zipfile.ZIP_DEFLATED
            n, extra = struct.unpack_from("<HH", header, 26)
            assert f.read(n).decode() == path
            f.read(extra)
            data = zlib.decompress(f.read(entry.compress_size), -15)
            assert len(data) == entry.file_size and zlib.crc32(data) == entry.CRC
            yield cv.imdecode(np.frombuffer(data, np.uint8), cv.IMREAD_COLOR)


def distort(frame, mode, i):
    if mode == "clean":
        return frame
    if mode in ("dark","bright"):
        return cv.convertScaleAbs(frame, alpha=.45 if mode == "dark" else 1.65)
    if mode.startswith("blur"):
        return cv.blur(frame, (int(mode[4:]), 1))
    if mode == "drop3":
        return np.zeros_like(frame) if 20 <= i < 23 else frame
    width = frame.shape[1]
    margin = (width-width*int(mode[4:])//100)//2
    masked = frame.copy()
    masked[:, margin:width-margin] = 0
    return masked


def read_sdd(root, key, frame, count):
    cap = cv.VideoCapture(str(root/(key+".mp4")))
    try:
        assert cap.isOpened()
        if frame:
            assert cap.set(cv.CAP_PROP_POS_FRAMES, frame)
        for _ in range(count):
            ok, x = cap.read()
            if not ok:
                raise ValueError(f"short read in {key}")
            yield x
    finally:
        cap.release()


def resize(x):
    return cv.resize(x, SIZE, interpolation=cv.INTER_AREA)


def describe(x):
    gray = cv.cvtColor(x, cv.COLOR_BGR2GRAY)
    thumb = cv.resize(gray, (16, 9), interpolation=cv.INTER_AREA).astype(float).ravel()
    thumb -= thumb.mean()
    return thumb / max(np.linalg.norm(thumb), 1e-9)


def encode_clip(root, key, frames, train=False):
    frames = [resize(x) for x in frames]
    means = [float(cv.mean(cv.cvtColor(x,cv.COLOR_BGR2GRAY))[0]) for x in frames]
    thumb = describe(frames[0])
    modes = ("clean",) if train else CONDITIONS
    feats = {k:np.stack([sobel_features(distort(x, k, i)) for i,x in enumerate(frames)])
             for k in modes}
    np.savez(root/(key+".npz"), **feats, thumb=thumb, luma=means)
    return float(np.mean(means))


def prepare(root):
    manifest, clips, refs = [], [], []
    for name, number, y, group in sources():
        key = f"{name}{number}"
        path = root/(key+".mp4")
        src = root/(key+".zip")
        if zipfile.is_zipfile(src):
            with zipfile.ZipFile(src) as z:
                path.write_bytes(z.read("video.mp4"))
        else:
            path.write_bytes(src.read_bytes())
        c = cv.VideoCapture(str(path))
        width, height, fps, count = (c.get(i) for i in (3,4,5,7))
        c.release()
        assert abs(fps-RATE) < .01 and count > 400
        manifest.append(dict(id=key, width=int(width), height=int(height), fps=fps,
                             frames=int(count), sha256_mp4=digest(path)))
        if group == "same":
            encode_clip(root, key, read_sdd(root, key, 30, 90), True)
            with np.load(root/(key+".npz")) as f:
                refs.append(f["thumb"])
        for fraction in (.25,.5,.75):
            start = int(count*fraction)
            assert start > 120 and start+N <= count
            clip = f"{key}_{start}"
            luma = encode_clip(root, clip, read_sdd(root, key, start, N))
            clips.append(dict(clip=clip, source=key, start=start, label=y, group=group, luma=luma))
        print(key, flush=True)
    for name, lo, hi in vis_ranges(root):
        frames = list(vis_frames(root, name, lo, hi))
        luma = encode_clip(root, name, frames)
        manifest.append(dict(id=name, width=frames[0].shape[1], height=frames[0].shape[0],
                             frames=N, byte_range=[lo,hi], sha256_range=digest(root/(name+".bin"))))
        clips.append(dict(clip=name, source=name, start=0, label=-1, group="vis", luma=luma))
    for clip in clips:
        with np.load(root/(clip["clip"]+".npz")) as f:
            clip["similarity"] = float(np.max(np.array(refs) @ f["thumb"]))
    result = dict(inputs=manifest, clips=clips)
    (root/"manifest.json").write_text(json.dumps(result, indent=2)+"\n")
    return result


def teach(root, seed, refined, sequences=None):
    lessons = ([(f"{name}{number}", label) for name,number,label,group in sources()
                if group == "same"] if sequences is None else
               [(name, i) for i, name in enumerate(sequences)])
    body = mn.MushroomBody(output_dim=len(KNOWN) if sequences is None else len(sequences),
                           seed=seed, learning_rule="decay",
                           decay_mode="time", decay=.5**.25, policy=mn.RejectionPolicy(.78,.58))
    policy = mn.RejectionPolicy(.20,.08) if refined else mn.RejectionPolicy(.32,.12)
    model = DualMemory(body, policy=policy, min_projection=.975 if refined else None)
    p = FrameProcessor(model, transform=lambda x:x, keyframes=KeyframePolicy())
    t = 0
    for _ in range(2):
        for name, label in lessons:
            p.reset_history()
            with np.load(root/f"{name}.npz") as f:
                for x in f["clean"]:
                    p.process(x, label=label, timestamp_ns=round(t*1e9/RATE))
                    t += 1
    saved = model.to_bytes()
    clone = DualMemory.from_bytes(saved)
    assert clone.to_bytes() == saved
    return clone


def processor(m, refined, features=False):
    opts = dict(transform=lambda x:x) if features else {}
    return FrameProcessor(m, temporal=TemporalPolicy(2,max_misses=2) if refined
                          else TemporalPolicy(), **opts)


def replay(m, refined, x):
    # Keep the confirmed bank read-only. Restore the short clock for every clip.
    clone = copy(m)
    clone._short = type(m.short).from_bytes(m.short.to_bytes())
    p = processor(clone, refined, True)
    pred = []
    for i, row in enumerate(x):
        r = p.process(row, timestamp_ns=round(i*1e9/RATE))
        pred.append(-1 if r.decision.unknown else r.decision.label)
    return np.array(pred)


def counts(pred, label):
    known = label >= 0
    correct = (pred == label) & known
    keep = pred >= 0
    return dict(accepted=int(keep.sum()), correct=int(correct.sum()),
                wrong=int((keep & ~correct).sum()), hit=bool(correct.any()),
                first=int(correct.argmax()) if correct.any() else None,
                any_accept=bool(keep.any()), during=int(keep[20:23].sum()),
                first_after=bool(correct[23]), post_correct=int(correct[23:].sum()))


def evaluate(root, out, manifest):
    records, models = [], []
    for seed in SEEDS:
        old, new = [teach(root, seed, refined) for refined in (False, True)]
        assert old.short.to_bytes() == new.short.to_bytes()
        assert old._confirmed.rows == new._confirmed.rows
        models.append(dict(seed=seed, confirmed=[sum(v[1]==y for v in new._confirmed.rows.values())
                                                 for y in range(len(KNOWN))]))
        print(models[-1], flush=True)
        for refined, m in enumerate((old, new)):
            saved = m.to_bytes()
            for c in manifest["clips"]:
                with np.load(root/(c["clip"]+".npz")) as f:
                    for condition in CONDITIONS:
                        pred = replay(m, refined, f[condition])
                        if condition == "drop3":
                            np.testing.assert_array_equal(clean[:20], pred[:20])
                        if condition == "clean":
                            clean = pred
                        records.append(dict(seed=seed, model="refined" if refined else "original",
                                            clip=c["clip"], condition=condition,
                                            **counts(pred,c["label"])))
            assert saved == m.to_bytes()
            print("exact", seed, refined, flush=True)
    out.mkdir(parents=True, exist_ok=True)
    (out/"drone.json").write_text(json.dumps(dict(version=mn.__version__, source=manifest,
        models=models, n=N, replay_rate=RATE, records=records), separators=(",",":"))+"\n")


def report(data, out):
    results = {}
    clips = data["source"]["clips"]
    refs = {c["clip"]:c for c in clips}
    for group in ("cross","campus","same"):
        values = sorted([c for c in clips if c["group"] == group],key=lambda c:c["similarity"])
        for i,c in enumerate(values):
            c["nearest"] = i >= len(values)*2//3
    for model in ("original","refined"):
        for condition in CONDITIONS:
            groups = defaultdict(list)
            for r in data["records"]:
                if (r["model"],r["condition"]) != (model,condition):
                    continue
                c = refs[r["clip"]]
                g = c["group"]
                groups[g].append(r)
                if condition == "clean":
                    groups[c["source"]].append(r)
                    if g != "vis":
                        groups[g+("_similar" if c["nearest"] else "_rest")].append(r)
                        groups[g+("_low" if c["luma"]<120 else "_high")].append(r)
            for key, rows in groups.items():
                count = len(rows)
                tot = lambda k: sum(z[k] for z in rows)
                results.setdefault(model,{}).setdefault(condition,{})[key] = dict(
                    clips=count, frames=count*N, correct=tot("correct"), wrong=tot("wrong"),
                    accepted=tot("accepted"), hit=tot("hit"), any_accept=tot("any_accept"),
                    during=tot("during"), first_after=tot("first_after"), post_correct=tot("post_correct"))
    (out/"drone_summary.json").write_text(json.dumps(results,indent=2)+"\n")
    return results


def timing(root, out, manifest):
    """Paired, predecoded processing and separately paced read-to-return timings."""
    clock = time.perf_counter_ns
    times = defaultdict(list)
    models = [teach(root, SEEDS[0], refined) for refined in (False, True)]
    parts = {k:(lo,hi) for k,lo,hi in vis_ranges(root)}
    seen = set()
    matches = 0
    for c in manifest["clips"]:
        if c["source"] in seen:
            continue
        seen.add(c["source"])
        key = c["source"]
        is_vis = key in parts
        dataset = "vis" if is_vis else "sdd"
        # Use the first disjoint test window of every recording.
        if is_vis:
            stream = vis_frames(root,key,*parts[key])
            cap = None
        else:
            cap = cv.VideoCapture(str(root/(key+".mp4")))
            assert cap.set(cv.CAP_PROP_POS_FRAMES,c["start"])
        frames = []
        p = processor(DualMemory.from_bytes(models[1].to_bytes()), True)
        live = []
        start = clock()
        for i in range(N):
            stamp = round(i*1e9/RATE)
            due = start+stamp
            delay = due-clock()
            if delay > 0:
                time.sleep(delay/1e9)
            t0 = clock()
            if cap is not None:
                ok, x = cap.read()
                if not ok:
                    raise ValueError(key)
            else:
                x = next(stream)
            t1 = clock()
            frame = resize(x)
            r = p.process(frame, timestamp_ns=stamp)
            end = clock()
            frames.append(frame)
            live.append(-1 if r.decision.unknown else r.decision.label)
            times[dataset+"_decode"].append(t1-t0)
            times[dataset+"_read_return"].append(end-t0)
            times[dataset+"_schedule_return"].append(end-due)
        if cap is not None:
            cap.release()
        with np.load(root/(c["clip"]+".npz")) as f:
            np.testing.assert_array_equal(live, replay(models[1],True,f["clean"]))
            for k, condition in enumerate(CONDITIONS):
                images = [distort(frame,condition,i) for i,frame in enumerate(frames)]
                for refined in ((0,1) if (k+len(seen))%2 else (1,0)):
                    model = models[refined]
                    p = processor(DualMemory.from_bytes(model.to_bytes()),refined)
                    labels = []
                    mode = "refined" if refined else "original"
                    for i, frame in enumerate(images):
                        stamp = round(i*1e9/RATE)
                        a = clock()
                        r = p.process(frame, timestamp_ns=stamp)
                        elapsed = clock()-a
                        times[mode+"_"+condition].append(elapsed)
                        if condition == "clean" and refined:
                            times["input_"+c["group"]].append(elapsed)
                        labels.append(-1 if r.decision.unknown else r.decision.label)
                    np.testing.assert_array_equal(labels, replay(model,refined,f[condition]))
                    matches += N
        print(key, "exact", flush=True)
    stats = {k:dict(n=len(v), ms=(np.percentile(v,[50,95,99])/1e6).tolist(),
                    over_period=int((np.array(v)>1e9/RATE).sum())) for k,v in times.items()}
    result = dict(python=platform.python_version(), opencv=cv.__version__,
                  exact_pairs=matches, percentiles=[50,95,99], stats=stats, ns=times)
    (out/"drone_latency.json").write_text(json.dumps(result,separators=(",",":"))+"\n")



def diagnostics(root, manifest):
    # Rank known labels before either gate, and measure pairwise separation
    # of familiar / unfamiliar images without choosing a new threshold.
    rows = []
    for seed in SEEDS:
        m = teach(root, seed, True)
        stats = defaultdict(list)
        for c in manifest["clips"]:
            model = copy(m)
            model._short = type(m.short).from_bytes(m.short.to_bytes())
            p = processor(model, True, True)
            with np.load(root/(c["clip"]+".npz")) as f:
                for i, x in enumerate(f["clean"]):
                    r = p.process(x, timestamp_ns=round(i*1e9/RATE))
                    for layer, scores in (("short", r.state.output), ("long", r.long_scores)):
                        best = float(np.max(scores))
                        hit = (np.sum(scores == best)==1 and scores.argmax()==c["label"])
                        stats[layer,c["group"]].append((best,hit,r.projection is not None))
        for layer in ("short","long"):
            novel = np.sort(np.array(stats[layer,"campus"])[:,0])
            for group in ("same","cross","campus","vis"):
                a = np.array(stats[layer,group])
                rank = (np.searchsorted(novel,a[:,0],"left")+np.searchsorted(novel,a[:,0],"right"))/2
                rows.append(dict(seed=seed,layer=layer,group=group,frames=len(a),
                                 hit=int(a[:,1].sum()),candidates=int(a[:,2].sum()),
                                 median=float(np.median(a[:,0])),auc_vs_campus=float(rank.mean()/len(novel))))
    return rows


def followup(root, out, manifest):
    # Frame indices are zero-based. Every source is known in three of seven folds.
    late, records = [], []
    for name, lo, hi in vis_ranges(root,96):
        luma = encode_clip(root, name+"_later", vis_frames(root,name,lo,hi,96))
        late.append(dict(id=name, byte_range=[lo,hi], luma=luma,
                         sha256_range=digest(root/(name+"_later.bin"))))
    names = [r["id"] for r in late]
    bank = {}
    for key in names:
        with np.load(root/(key+"_later.npz")) as f:
            bank[key] = {condition:f[condition] for condition in CONDITIONS}
    for fold in range(len(names)):
        teach_ids = (names[fold:]+names[:fold])[:3]
        for seed in SEEDS:
            old, new = [teach(root, seed, r, teach_ids) for r in (False,True)]
            assert old.short.to_bytes() == new.short.to_bytes()
            assert old._confirmed.rows == new._confirmed.rows
            for r, m in enumerate((old,new)):
                saved = m.to_bytes()
                for key in names:
                    y = teach_ids.index(key) if key in teach_ids else -1
                    for k, x in bank[key].items():
                        pred = replay(m,r,x)
                        records.append(dict(fold=fold, seed=seed, id=key, label=y,
                                            model="refined" if r else "original", condition=k,
                                            **counts(pred,y)))
                assert saved == m.to_bytes()
        print("fold", fold, flush=True)
    result = dict(later=late, records=records, diagnostics=diagnostics(root,manifest))
    (out/"drone_followup.json").write_text(json.dumps(result,separators=(",",":"))+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache",type=Path,default=Path("build/flight132"))
    parser.add_argument("--out",type=Path,default=Path("results/v1.3.2"))
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--timing", action="store_true")
    parser.add_argument("--followup", action="store_true")
    args = parser.parse_args()
    if args.fetch:
        fetch(args.cache)
    if args.prepare:
        prepare(args.cache)
    if args.evaluate or args.timing or args.followup:
        args.out.mkdir(parents=True,exist_ok=True)
        manifest = json.loads((args.cache/"manifest.json").read_text())
        if args.evaluate:
            evaluate(args.cache, args.out, manifest)
            report(json.loads((args.out/"drone.json").read_text()),args.out)
        if args.timing:
            timing(args.cache, args.out, manifest)
        if args.followup:
            followup(args.cache, args.out, manifest)

