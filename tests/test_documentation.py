"""Run the published examples against the installed package."""
from importlib.util import find_spec
import json
from pathlib import Path
import re
import runpy

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("filename", ["README.md", "docs/API.en.md", "docs/PYPI.md"])
def test_python_snippets(filename, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    source = (ROOT / filename).read_text(encoding="utf8")
    blocks = re.findall(r"```python\n(.*?)```", source, re.S)
    assert blocks
    namespace = {}
    for block in blocks:
        # Constructing a processor with local landmarks loads the video extra
        # even when the snippet does not import cv2 directly.
        if ("LocalPolicy(" in block or "import cv2" in block) and find_spec("cv2") is None:
            continue
        if "import torch" in block:
            try:
                import torch
            except ModuleNotFoundError:
                continue
        exec(compile(block, filename, "exec"), namespace)


def test_torch_example():
    pytest.importorskip("torch")
    runpy.run_path(str(ROOT / "examples/torch_dataset.py"))


def test_notebook(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    notebook = json.loads((ROOT / "examples/MushroomNet.ipynb").read_text(encoding="utf8"))
    namespace = {}
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            code = "".join(cell["source"])
            if not code.startswith("%pip "):
                exec(compile(code, "MushroomNet.ipynb", "exec"), namespace)
    assert (tmp_path / "mn-demo/report.html").is_file()
