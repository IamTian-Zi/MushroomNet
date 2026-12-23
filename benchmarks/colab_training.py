"""Build a portable training benchmark with a verified copy of the 0.9.3 release."""
import base64
import io
import json
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

from .colab import ROOT, FILES
from .training import baseline


def build():
    if 'version = "0.9.5"' in (ROOT/"pyproject.toml").read_text(encoding="utf8"):
        from .colab_dispatch import build as build_dispatch
        return build_dispatch()
    if 'version = "0.9.4"' not in (ROOT/"pyproject.toml").read_text(encoding="utf8"):
        raise RuntimeError("refusing to overwrite the 0.9.4 notebook with a different release")
    stream = io.BytesIO()
    with ZipFile(stream,"w") as z:
        for name in FILES + ["tests/test_parallel.py","tests/test_pipeline.py",
                             "python/mushroomnet/parallel.cu","python/mushroomnet/_cuda.py",
                             "benchmarks/parallel.py","benchmarks/training.py"]:
            z.writestr(ZipInfo(name),(ROOT/name).read_bytes(),compress_type=ZIP_DEFLATED)
        z.writestr(ZipInfo("benchmarks/__init__.py"),"")
        z.writestr(ZipInfo("benchmarks/legacy093.zip"),baseline(),compress_type=ZIP_DEFLATED)
    payload = base64.b64encode(stream.getvalue()).decode("ascii")
    cells = []
    def cell(source, kind="code"):
        entry = dict(cell_type=kind,metadata={},source=source.strip().splitlines(True))
        if kind == "code":
            entry.update(outputs=[],execution_count=None)
        cells.append(entry)
    cell("""# MushroomNet 0.9.4 · 训练并发与 0.9.3 同卡对照
选择 GPU 并运行全部单元。笔记本已嵌入两版源码。先跑回归测试，再交替测量六轮，逐组核对结果。
online 和 trainer 对比两个版本。projection 比较训练候选生成与回传。overlap 只比较新版预提交开关。
最后一格包含完整 JSON 数据。""","markdown")
    cell('''import torch, os, subprocess, platform, sys, tempfile, zipfile, base64, io
from pathlib import Path
assert torch.cuda.is_available(), "请选择 GPU 运行时"
print(platform.platform(), sys.version, torch.__version__, torch.version.cuda, torch.cuda.get_device_name())
print(subprocess.check_output(["nvcc","--version"],text=True))
os.environ["MUSHROOMNET_CUDA_BACKEND"]="fused"
work = Path(tempfile.mkdtemp(prefix="mushroomnet094-"))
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
path = work/"training.json"
def summary():
    raw = path.read_bytes()
    data = json.loads(raw)
    import pandas as pd
    df = pd.DataFrame(data["rows"])
    print(data["gpu"],"pairs",len(df))
    display(df.groupby("kind").speedup.agg(["min","median","max","count"]))
    if "dataset" in df:
        display(df.groupby("dataset").speedup.agg(["min","median","max","count"]))
    print("training.json",len(raw),hashlib.sha256(raw).hexdigest())
    display(HTML("<details><summary>training.json</summary><pre>"+html.escape(raw.decode())+"</pre></details>"))
try:
    run("-m","benchmarks.training","--output",str(path))
finally:
    if path.exists():
        summary()
''')
    for entry in cells:
        if entry["cell_type"] == "code":
            compile("".join(entry["source"]), "cell", "exec")
    nb = dict(nbformat=4,nbformat_minor=0,cells=cells,
              metadata=dict(accelerator="GPU",kernelspec=dict(name="python3",display_name="Python 3")))
    path = ROOT/"results/v0.9.4/MushroomNet_v0_9_4.ipynb"
    path.parent.mkdir(exist_ok=True,parents=True)
    path.write_text(json.dumps(nb,ensure_ascii=False,indent=1),encoding="utf8")
    print(path)


if __name__ == "__main__":
    build()
