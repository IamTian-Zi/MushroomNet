import json
import subprocess

import pytest

from benchmarks import archive


@pytest.mark.parametrize("name", ["device", "parallel", "training", "dispatch"])
def test_report_template_from_history_or_local_copy(tmp_path, monkeypatch, name):
    monkeypatch.setattr(archive, "ROOT", tmp_path)
    filename = f"{name}_report.html"

    def read_blob(args, *, cwd, stderr):
        assert args[-1] == f"{archive.SNAPSHOT}:benchmarks/{filename}"
        return b"original"

    monkeypatch.setattr(subprocess, "check_output", read_blob)
    assert archive.report_template(name) == "original"
    local = tmp_path / "docs/report-templates" / filename
    local.parent.mkdir(parents=True)
    local.write_bytes(b"offline\r\n")
    assert archive.report_template(name) == "offline\n"


def test_baseline_local_copy_without_git(tmp_path, monkeypatch):
    monkeypatch.setattr(archive, "ROOT", tmp_path)
    notebook = tmp_path / "results/v0.9.4/MushroomNet_v0_9_4.ipynb"
    notebook.parent.mkdir(parents=True)
    notebook.write_text(json.dumps({"cells": []}), encoding="utf8")
    assert archive.archived_notebook("0.9.4") == {"cells": []}


def test_baseline_from_history_and_shallow_clone(tmp_path, monkeypatch):
    monkeypatch.setattr(archive, "ROOT", tmp_path)

    def read_blob(args, *, cwd, stderr):
        assert cwd == tmp_path
        assert args == ["git", "cat-file", "blob",
                        f"{archive.SNAPSHOT}:results/v0.9.2/MushroomNet_v0_9_2.ipynb"]
        return b'{"cells": []}'

    monkeypatch.setattr(subprocess, "check_output", read_blob)
    assert archive.archived_notebook("0.9.2") == {"cells": []}

    def missing(*args, **kwargs):
        raise subprocess.CalledProcessError(128, args)

    monkeypatch.setattr(subprocess, "check_output", missing)
    with pytest.raises(FileNotFoundError, match="MushroomNet_v0_9_3.ipynb"):
        archive.archived_notebook("0.9.3")
