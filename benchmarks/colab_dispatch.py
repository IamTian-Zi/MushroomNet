"""Portable Colab test with verified old sources and the new CUDA selector."""
import base64
import io
import json
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

from .colab import ROOT, FILES
from .dispatch import archive094


def build():
    if 'version = "0.9.5"' not in (ROOT/"pyproject.toml").read_text(encoding="utf8"):
        raise RuntimeError("refusing to overwrite v0.9.5 with a different release")
    raw = archive094()
    stream = io.BytesIO()
    with ZipFile(stream,"w") as z:
        for name in FILES + ["tests/test_parallel.py","tests/test_pipeline.py",
                             "tests/test_training_callbacks.py","tests/test_dispatch.py",
                             "python/mushroomnet/parallel.cu","python/mushroomnet/topk_filter.cuh",
                             "python/mushroomnet/_cuda.py","benchmarks/parallel.py","benchmarks/dispatch.py"]:
            z.writestr(ZipInfo(name),(ROOT/name).read_bytes(),compress_type=ZIP_DEFLATED)
        z.writestr(ZipInfo("benchmarks/__init__.py"),"")
        z.writestr(ZipInfo("benchmarks/legacy094.zip"),raw,compress_type=ZIP_DEFLATED)
    payload = base64.b64encode(stream.getvalue()).decode()
    nb = json.loads((ROOT/"results/v0.9.4/MushroomNet_v0_9_4.ipynb").read_text(encoding="utf8"))
    cells = nb["cells"]
    cells[0]["source"] = ["# MushroomNet 0.9.5 · 自动 Top-K 与 0.9.4 同卡对照\n",
                          "选择 GPU，运行全部单元。先验证边界和手动选择，再交替计时六轮。\n",
                          "按输入分布与 batch 核对有序候选、读出和训练快照。手动对照单独统计。"]
    cells[1]["source"] = "".join(cells[1]["source"]).replace("mushroomnet094","mushroomnet095").splitlines(True)
    cells[2]["source"] = ['payload = "'+payload+'"\n']+cells[2]["source"][1:]
    cells[3]["source"] = (''.join(cells[3]["source"]).replace("training.json","dispatch.json")
                          .replace("benchmarks.training","benchmarks.dispatch").replace('"kind"','"task"')
                          .replace('"dataset"','"source"').replace('df.groupby("source")',
                          'df[df.policy=="auto"].groupby(["source","task"])')).splitlines(True)
    for cell in cells[1:]:
        compile("".join(cell["source"]),"notebook","exec")
    dest = ROOT/"results/v0.9.5/MushroomNet_v0_9_5.ipynb"
    dest.parent.mkdir(exist_ok=True,parents=True)
    dest.write_text(json.dumps(nb,ensure_ascii=False,indent=1),encoding="utf8")
    print(dest)


if __name__=="__main__":
    build()
