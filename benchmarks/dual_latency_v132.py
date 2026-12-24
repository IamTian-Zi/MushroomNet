"""Paired old and new installs, one worker timed at a time on identical inputs."""
import argparse
from contextlib import ExitStack
from itertools import islice
import json
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns as clock, sleep

import numpy as np

MODES = ["1.3.1", "base", "temporal", "dual", "combined"]


def worker(target, path):
    sys.path.insert(0, str(target))
    import mushroomnet as mn
    from mushroomnet.stream import FrameProcessor
    from dual_v132 import teach, training
    import cv2
    cv2.setNumThreads(1)
    assert Path(mn.__file__).resolve().is_relative_to(target.resolve())
    actual = mn.__version__
    assert actual == ("1.3.1" if "--old" in sys.argv else "1.3.2")
    if actual == "1.3.2":
        from mushroomnet.stream import TemporalPolicy
    with np.load(path) as data:
        frames, probes = data["frames"], data["probes"]
        thresholds = data["thresholds"]
    data = training((8,2))
    base,_ = teach(data,123,False)
    if actual == "1.3.2":
        dual,_ = teach(data,123,True,thresholds)
    print("ready",flush=True)
    for line in sys.stdin:
        mode = line.strip()
        if mode == "end":
            break
        opts = {"temporal":TemporalPolicy()} if mode in ("temporal","combined") else {}
        model = dual if mode in ("dual","combined") else base
        def processor(**kwargs):
            return FrameProcessor(type(model).from_bytes(model.to_bytes()), **opts, **kwargs)
        p = processor(transform=lambda x:x)
        core = []
        for j,x in enumerate(probes):
            if j % 9 == 0:
                p.reset_history()
            stamp = round(j*1e9/60)
            before = clock()
            p.process(x,timestamp_ns=stamp)
            core.append(clock()-before)
        p = processor()
        for f in frames[:5]:
            p.process(f,timestamp_ns=0)
        p.reset_history()
        timings, age = [],[]
        start = clock()
        for i,f in enumerate(frames):
            stamp = round(i*1e9/60)
            due = start+stamp
            wait = due-clock()
            if wait > 0:
                sleep(wait/1e9)
            t0 = clock()
            p.process(f,timestamp_ns=stamp)
            t1 = clock()
            timings.append(t1-t0)
            age.append(t1-due)
        print(json.dumps(dict(mode=mode, core_ns=core, image_ns=timings, scheduled_ns=age)),
              flush=True)


def run(out,old,new):
    from video_v12 import cv, render, decoded
    from dual_v132 import clips
    cv.setNumThreads(1)
    thresholds=json.loads((out/"comparison.json").read_text())["validation"]["thresholds"]
    records=[]
    with TemporaryDirectory() as folder, ExitStack() as stack:
        path = Path(folder)/"frames.npz"
        movie = Path(folder)/"same.avi"
        render(movie)
        images = np.stack(list(islice(decoded(movie),60)))
        known,labels = clips("test")
        probes = known[labels>=0].reshape(-1,750)
        np.savez(path,frames=images,probes=probes,thresholds=thresholds)
        processes = []
        for flag, target in (("--old",old),("--new",new)):
            p = stack.enter_context(subprocess.Popen(
                [sys.executable,__file__,path,flag,target,"--worker"],
                stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True))
            processes.append(p)
            assert p.stdout.readline().strip()=="ready"
        try:
            for i in range(len(MODES)):
                for mode in MODES[i:]+MODES[:i]:
                    p=processes[int(mode!="1.3.1")]
                    print(mode,file=p.stdin,flush=True)
                    records.append(json.loads(p.stdout.readline()))
                print("round",i+1,flush=True)
        finally:
            for p in processes:
                if p.poll() is None:
                    print("end",file=p.stdin,flush=True)
        for p in processes:
            assert p.wait()==0
    summary = {}
    for mode in MODES:
        rows = [r for r in records if r["mode"]==mode]
        summary[mode]={key:(np.percentile(np.concatenate([r[key] for r in rows]),
                                        [50,95,99])/1e6).tolist()
                       for key in ("core_ns","image_ns","scheduled_ns")}
    result=dict(python=platform.python_version(),opencv=cv.__version__,os=platform.platform(),
                percentiles=[50,95,99], milliseconds=summary,blocks=records)
    (out/"latency.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--worker",action="store_true")
    parser.add_argument("--old",type=Path,default=Path("build/v131-pkg"))
    parser.add_argument("--new",type=Path,default=Path("build/v132-pkg"))
    args=parser.parse_args()
    if args.worker:
        worker(args.old if "--old" in sys.argv else args.new,args.out)
    else:
        run(args.out,args.old,args.new)
