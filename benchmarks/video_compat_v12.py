"""Compare two --target installs on identical features. See results/v1.2/README.md."""
from pathlib import Path
import numpy as np, subprocess, sys, json
from tempfile import TemporaryDirectory
from video_v12 import render, decoded, sobel_features, cv

if len(sys.argv) != 4:
    raise SystemExit("usage: video_compat_v12.py OLD_TARGET NEW_TARGET OUTPUT.json")

cv.setNumThreads(1)
code = """
import numpy as np,sys,hashlib,json
sys.path.insert(0,sys.argv[1])
import mushroomnet as mn
frames=np.load(sys.argv[2])
out={'version':mn.__version__}
for rule in ['binary','count','decay']:
    m=mn.MushroomBody(learning_rule=rule)
    d=hashlib.sha256()
    for i,x in enumerate(frames):
        state=m.forward(x)
        d.update(state.active.tobytes())
        d.update(state.output.tobytes())
        d.update(repr(state.decide()).encode())
        if i%3:state.learn(i%2,group='route')
    out[rule]=[d.hexdigest(),hashlib.sha256(m.to_bytes()).hexdigest()]
print(json.dumps(out))
"""
with TemporaryDirectory() as folder:
    path=Path(folder)/'scene.avi'
    render(path)
    features=Path(folder)/'frames.npy'
    np.save(features,np.stack([sobel_features(x) for x in decoded(path)]))
    targets = [json.loads(subprocess.check_output([sys.executable,'-c',code,t,features],text=True)) for t in sys.argv[1:3]]
    versions = [t["version"] for t in targets]
    assert versions in (['1.1.2', '1.2.0'], ['1.2.0', '1.3.0'], ['1.3.0', '1.3.1'],
                        ['1.3.1', '1.3.2']), versions
    for rule in ('binary','count','decay'):
        assert targets[0][rule]==targets[1][rule],rule
    print("360 frames, 240 writes, 3 rules, exact outputs and checkpoints")
    Path(sys.argv[3]).write_text(json.dumps(targets,indent=2)+'\n',encoding="utf-8")
