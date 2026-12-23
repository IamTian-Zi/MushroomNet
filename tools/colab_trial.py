"""Create the single-file Colab demo from the exact Linux trial ZIP."""
import base64
import hashlib
import json
from pathlib import Path
import textwrap

DIST = Path(__file__).resolve().parents[1] / "dist"
ZIP = DIST / "MushroomNet-1.0.0rc2-linux-x86_64.zip"


def code(source, cell_id, hide=False):
    compile(source, cell_id, "exec")
    meta = {"id": cell_id}
    if hide:
        meta["cellView"] = "form"
    return dict(cell_type="code", execution_count=None, metadata=meta,
                outputs=[], source=source.splitlines(keepends=True))


def build():
    data = ZIP.read_bytes()
    payload = "\n".join(textwrap.wrap(base64.b64encode(data).decode("ascii"), 1024,
                                      break_on_hyphens=False))
    install = f'''#@title 1　校验并安装 MushroomNet 1.0.0rc2（已内嵌 Linux 安装包）
import base64, hashlib, platform, subprocess, sys, tempfile
from pathlib import Path
print(platform.system(), platform.machine(), platform.libc_ver(), "Python", platform.python_version())
archive = base64.b64decode("""{payload}""")
assert hashlib.sha256(archive).hexdigest() == "{hashlib.sha256(data).hexdigest()}"
print("ZIP SHA256", hashlib.sha256(archive).hexdigest())
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "{ZIP.name}"
    path.write_bytes(archive)
    subprocess.run([sys.executable, "-m", "pip", "install", "--no-cache-dir", str(path)], check=True)
del archive
import mushroomnet as mn
import numpy as np
assert mn.__version__ == "1.0.0rc2"
print("Installed", mn.__version__, "NumPy", np.__version__, mn.__file__)
'''
    memory = '''# 2　输入、训练、图像批处理和存档回读
x = np.eye(4, dtype=np.float32)
y = np.array([0, 1, 0, 1])
for rule in ("binary", "count", "decay"):
    model = mn.MushroomBody(4, kc_dim=128, fan_in=2, top_k=8, output_dim=2, learning_rule=rule)
    assert model.predict_label(x[0]) is None
    model.fit(x, y)
    scores = model.predict_batch(x)
    np.testing.assert_array_equal(scores.argmax(axis=1), y)
    np.testing.assert_array_equal(scores, np.stack([model.predict(row) for row in x]))
    np.testing.assert_array_equal(scores, model.predict_images(x.reshape(4,2,2).astype("uint8")))
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "example.mnet"
        model.save(path)
        restored = mn.load(path)
        np.testing.assert_array_equal(restored.predict_batch(x), scores)
        model.learn(x[1], 0)
        restored.learn(x[1], 0)
        assert restored.to_bytes() == model.to_bytes()
    print(rule, scores.argmax(axis=1).tolist(), "batch / images / reload / update OK")
'''
    torch = '''# 3　PyTorch Dataset 训练与 NumPy 读出对照
import torch
from mushroomnet.torch import MushroomLayer
data = torch.utils.data.TensorDataset(torch.from_numpy(x), torch.from_numpy(y))
memory = mn.MushroomBody(4, 128, 2, 8, 2)
mn.Trainer(memory).fit(data, batch_size=2)
head = MushroomLayer(memory)
out = head(torch.from_numpy(x))
np.testing.assert_array_equal(out.numpy(), memory.predict_batch(x))
np.testing.assert_array_equal(out.argmax(dim=1).numpy(), y)
print("PyTorch", torch.__version__, "device", head.device, "Dataset + MushroomLayer OK")
'''
    homing = '''# 4　运行视觉归巢示例，报告可从左侧文件栏下载
folder = Path(tempfile.mkdtemp(prefix="mn-demo-", dir="."))
result = subprocess.run([sys.executable, "-m", "mushroomnet.visual_homing", "--output", str(folder)],
                        check=True, capture_output=True, text=True)
print(result.stdout)
assert "Trained: 24/24 arrived" in result.stdout and "Untrained: 0/24 arrived" in result.stdout
assert (folder / "report.html").stat().st_size > 1000
print("MUSHROOMNET_COLAB_PASS", mn.__version__, "Python", platform.python_version(), "NumPy", np.__version__)
'''
    cells = [dict(cell_type="markdown", metadata={"id": "intro"}, source=[
        "# MushroomNet 1.0.0rc2 · Linux 与 Colab 体验\n",
        "在新建的标准 CPU 运行时点击「全部运行」。已内嵌同一份 Linux x86_64 ZIP，无需手动上传、挂载云盘或购买 GPU。\n",
        "示例验证训练样本回忆与接口一致性。最后生成 24 组归巢对照，运行时结束前可下载报告。"]),
        code(install, "install", True), code(memory, "memory"), code(torch, "torch"),
        code(homing, "homing")]
    nb = dict(cells=cells, metadata={"kernelspec": {"display_name":"Python 3","name":"python3"},
              "colab": {"provenance":[]}}, nbformat=4, nbformat_minor=0)
    dest = DIST / "MushroomNet_1_0_0rc2_Colab.ipynb"
    dest.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print(dest, dest.stat().st_size)


if __name__ == "__main__":
    build()
