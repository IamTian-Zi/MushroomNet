"""Build a self-contained Colab notebook from an explicit source allowlist."""

import base64
import io
import json
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

from .archive import report_template


ROOT = Path(__file__).resolve().parents[1]
FILES = ["CMakeLists.txt", "pyproject.toml", "bindings/module.cpp",
         "include/mushroomnet/mushroom_body.hpp", "src/mushroom_body.cpp",
         "src/inference.cpp", "src/checkpoint.cpp", "tests/test_device.py",
         "tests/test_trainer.py", "tests/test_torch.py", "benchmarks/device.py",
         "benchmarks/batch.py", "benchmarks/scale.py", "benchmarks/device_report.py",
         "benchmarks/archive.py", "python/mushroomnet/homing_report.html"]
FILES.extend("python/mushroomnet/"+name for name in
             ("__init__.py", "_tensor.py", "decision.py", "torch.py", "trainer.py", "visual_homing.py"))


def build():
    # The archived v0.9.2 notebook is the source of the paired baseline.
    # Do not replace it with the current Python package on later releases.
    if 'version = "0.9.2"' not in (ROOT/"pyproject.toml").read_text(encoding="utf8"):
        from .colab_parallel import build as build_parallel
        return build_parallel()
    stream = io.BytesIO()
    with ZipFile(stream, "w") as z:
        for file in FILES:
            z.writestr(ZipInfo(file), (ROOT/file).read_bytes(), compress_type=ZIP_DEFLATED)
        z.writestr(ZipInfo("docs/report-templates/device_report.html"),
                   report_template("device"), compress_type=ZIP_DEFLATED)
        z.writestr("benchmarks/__init__.py", "")
    payload = base64.b64encode(stream.getvalue()).decode("ascii")
    cells = []

    def cell(code, kind="code"):
        entry = dict(cell_type=kind, metadata={}, source=code.strip().splitlines(True))
        if kind == "code":
            entry.update(outputs=[], execution_count=None)
        cells.append(entry)

    cell("""# MushroomNet 0.9.2 · CPU 与 GPU 对照
选择 GPU 运行时后运行全部单元格。源码已随此笔记本打包，编译到临时目录，不需要挂载云盘。
第一组实验测合成输入和批量性能，第二组使用 torchvision 下载三个数据集并各抽取 512 条训练、256 条测试样本。
同一运行时中计算 CPU 与 CUDA 中位用时，比较训练快照、预测分数及类别。另测 12 组有序在线训练。最后一个单元格下载压缩包，包含两份 JSON 和离线报告。""", "markdown")
    cell("""import torch, platform, sys
print(platform.platform(), sys.version, torch.__version__, torch.version.cuda)
if not torch.cuda.is_available():
    raise RuntimeError("请在更改运行时类型中选择 GPU 后重新连接")
print(torch.cuda.get_device_name(0))
""")
    cell('''import base64, io, zipfile, tempfile, subprocess
from pathlib import Path
work = Path(tempfile.mkdtemp(prefix="mushroomnet-"))
payload = "''' + payload + '''"
with zipfile.ZipFile(io.BytesIO(base64.b64decode(payload))) as z:
    print(z.namelist())
    z.extractall(work)
def run(*args):
    with subprocess.Popen([sys.executable, "-u", *args], cwd=work, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True) as p:
        for line in p.stdout:
            print(line, end="", flush=True)
        if p.wait():
            raise RuntimeError(f"命令未通过，请查看上方输出 {args}")
run("-m", "pip", "install", "--no-deps", "--force-reinstall", ".")
run("-m", "pytest", "-q", "tests")
print(work)
''')
    cell('''import json, pandas as pd
path = work/"results/v0.9.2/device.json"
run("-m", "benchmarks.device", "--images", "--output", str(path))
''')
    cell('''report = json.loads(path.read_text())
print(path, report["gpu"], report["errors"])
infer, train = [pd.DataFrame(report[k]) for k in ("inference","training")]
display(infer.pivot(index=["kc", "rule"], columns="batch", values="speedup").round(3))
display(train.groupby(["dataset","rule"])[["cpu_train_ms","cuda_train_ms","cpu_accuracy","cuda_accuracy"]].mean())
for table in (infer, train):
    print("rows", len(table), "max_abs", table.max_abs.max(), "label_changes", table.label_changes.sum())
print("same_training", train.same_training.sum(), "round_trip", train.round_trip.sum())
print("peak_cuda_MiB", infer.cuda_peak_bytes.max()/2**20)
''')
    cell('''run("-m", "benchmarks.scale")
run("-m", "benchmarks.device_report")
''')
    cell('''from google.colab import files
bundle = work/"MushroomNet_v0.9.2_results.zip"
with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as z:
    for name in ("device.json", "scale.json", "device.html"):
        z.write(path.parent/name, name)
files.download(str(bundle))''')
    notebook = dict(nbformat=4, nbformat_minor=0,
                    metadata=dict(accelerator="GPU", kernelspec=dict(name="python3", display_name="Python 3")),
                    cells=cells)
    path = ROOT/"results/v0.9.2/MushroomNet_v0_9_2.ipynb"
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf8")
    print(path)


if __name__ == "__main__":
    build()
