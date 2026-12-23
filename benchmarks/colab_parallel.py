"""Build the paired CUDA notebook with both release implementations embedded."""

import base64
import io
import json
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

from .colab import ROOT, FILES
from .parallel import legacy_files


def build():
    if 'version = "0.9.3"' not in (ROOT/"pyproject.toml").read_text(encoding="utf8"):
        from .colab_training import build as build_training
        return build_training()
    archive,_ = legacy_files()
    stream = io.BytesIO()
    with ZipFile(stream,"w") as z:
        for name in FILES + ["tests/test_parallel.py","python/mushroomnet/parallel.cu",
                             "benchmarks/concurrency.py",
                             "python/mushroomnet/_cuda.py","benchmarks/parallel.py"]:
            z.writestr(ZipInfo(name),(ROOT/name).read_bytes(),compress_type=ZIP_DEFLATED)
        z.writestr("benchmarks/__init__.py","")
        z.writestr("benchmarks/legacy092.zip",archive)
    payload = base64.b64encode(stream.getvalue()).decode("ascii")
    cells = []
    def cell(source, kind="code"):
        entry = dict(cell_type=kind, metadata={}, source=source.strip().splitlines(True))
        if kind=="code":
            entry.update(outputs=[], execution_count=None)
        cells.append(entry)
    cell("""# MushroomNet 0.9.3 · 并行 CUDA 与 0.9.2 配对实测
选择 GPU 运行时并运行全部单元。两版源码随笔记本保存，共用经逐文件核对的 C++ 核心。
强制启用新内核，无法编译时直接报错。交替执行两版并比较完整结果，计时包含传输。
最后一格保存可展开的 JSON 原始数据，保存笔记本后无需保留运行时。""","markdown")
    cell('''import torch, os, subprocess, platform, sys, tempfile, zipfile, base64, io
from pathlib import Path
assert torch.cuda.is_available(), "请选择 GPU 运行时"
print(platform.platform(), sys.version, torch.__version__, torch.version.cuda, torch.cuda.get_device_name())
print(subprocess.check_output(["nvcc","--version"],text=True))
os.environ["MUSHROOMNET_CUDA_BACKEND"]="fused"
work = Path(tempfile.mkdtemp(prefix="mushroomnet093-"))
print(work)
''')
    cell('''payload = "''' + payload + '''"
with zipfile.ZipFile(io.BytesIO(base64.b64decode(payload))) as z:
    z.extractall(work)
def run(*args):
    with subprocess.Popen([sys.executable,"-u",*args], cwd=work, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True) as p:
        for line in p.stdout:
            if "%|" not in line or "100%|" in line:
                print(line, end="", flush=True)
        if p.wait():
            raise RuntimeError(f"执行未通过 {args}")
run("-m","pip","install","--force-reinstall","--no-deps",".")
run("-m","pytest","-q","-x","--tb=short","tests")
''')
    cell('''import json, html, hashlib
from IPython.display import HTML, display
path = work/"parallel.json"
def summary():
    raw = path.read_bytes()
    data = json.loads(raw)
    import pandas as pd
    df = pd.DataFrame(data["rows"])
    print(data["gpu"],"pairs",len(df),"rows",df.rows.sum(),"max_abs",df.max_abs.max(),"label_changes",df.labels_changed.sum())
    print("snapshots",df.same_training.sum(),"histories",df.same_history.sum())
    display(df.groupby("kind").speedup.agg(["min","median","max","count"]))
    display(df[df.kind=="predict"].pivot(index=["kc","rule"],columns="batch",values="speedup").round(3))
    print("parallel.json",len(raw),hashlib.sha256(raw).hexdigest())
    display(HTML("<details><summary>parallel.json</summary><pre>"+html.escape(raw.decode())+"</pre></details>"))
try:
    run("-m","benchmarks.parallel","--output",str(path),"--images","MNIST","FashionMNIST","CIFAR10")
finally:
    if path.exists():
        summary()
''')
    cell('''# 固定相同输入和内核，仅改变每次调度的图像数。
run("-m","benchmarks.concurrency")
raw = (work/"results/v0.9.3/concurrency.json").read_bytes()
print("concurrency.json",len(raw),hashlib.sha256(raw).hexdigest())
print(raw.decode())
''')
    notebook = dict(nbformat=4,nbformat_minor=0,cells=cells,
                    metadata=dict(accelerator="GPU", kernelspec=dict(name="python3",display_name="Python 3")))
    path=ROOT/"results/v0.9.3/MushroomNet_v0_9_3.ipynb"
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(notebook,ensure_ascii=False,indent=1),encoding="utf8")
    print(path)


if __name__=="__main__":
    build()
