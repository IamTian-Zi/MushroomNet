"""Build a reproducible, isolated CUDA study around the archived release."""
import ast
import base64
import hashlib
import io
import json
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

from .colab import ROOT
from .topk_study import SOURCE


def build():
    src = ROOT/"results/v0.9.4/MushroomNet_v0_9_4.ipynb"
    nb = json.loads(src.read_text(encoding="utf8"))
    cells = nb["cells"]
    cell = "".join(cells[2]["source"])
    raw = base64.b64decode(ast.literal_eval(cell.split("payload = ")[1].splitlines()[0]))
    if hashlib.sha256(raw).hexdigest()!="83836afb866e55e3fde3a728cfdc484c0f5e8342b47b429a6c15d0b335425486":
        raise ValueError("wrong archive")
    out = io.BytesIO()
    with ZipFile(io.BytesIO(raw)) as source, ZipFile(out,"w") as dest:
        assert hashlib.sha256(source.read("python/mushroomnet/parallel.cu")).hexdigest()==SOURCE
        for name in source.namelist():
            if not name.endswith(".zip") and not name.startswith("tests/"):
                dest.writestr(ZipInfo(name),source.read(name),compress_type=ZIP_DEFLATED)
        for name in ("benchmarks/topk_filter.cuh","benchmarks/topk_study.py"):
            dest.writestr(ZipInfo(name),(ROOT/name).read_bytes(),compress_type=ZIP_DEFLATED)
    cells[0]["source"] = ["# MushroomNet · 百万 KC 的 Top-K 筛选实验\n",
                          "同一张 GPU、同一份 v0.9.4。只改变首轮候选筛选，先验证边界，再交替测六轮。\n",
                          "select 包含返回主机的时间，learn 包含清空记忆，predict 读取训练后的记忆。"]
    cells[1]["source"] = "".join(cells[1]["source"]).replace("mushroomnet094-","topk-study-").splitlines(True)
    cells[2]["source"] = ['payload = "'+base64.b64encode(out.getvalue()).decode()+'"\n'] + [
        line for line in cell.splitlines(True)[1:] if not line.startswith('run("-m","pytest"')]
    cells[3]["source"] = (''.join(cells[3]["source"]).replace("benchmarks.training","benchmarks.topk_study")
                          .replace("training.json","timing.json").replace('"kind"','"task"')
                          .replace('"dataset"','"distribution"')).splitlines(True)
    for c in cells[1:]:
        compile("".join(c["source"]),"colab","exec")
    path = ROOT/"results/topk_study/MushroomNet_TopK.ipynb"
    path.parent.mkdir(exist_ok=True,parents=True)
    path.write_text(json.dumps(nb,ensure_ascii=False,indent=1),encoding="utf8")
    print(path)


if __name__=="__main__":
    build()
