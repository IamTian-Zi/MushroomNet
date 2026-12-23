"""Read historical benchmark inputs without running cells or downloading code."""

import json
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]
# Original notebooks and their version-specific GPU report templates.
SNAPSHOT = "be433b7e740665c720818eb530526be4e48ade92"


def _read_snapshot(path: str, local: Path) -> bytes:
    """Prefer an explicit local copy, then the immutable copy in Git history."""
    if local.is_file():
        return local.read_bytes()
    try:
        return subprocess.check_output(
            ["git", "cat-file", "blob", f"{SNAPSHOT}:{path}"],
            cwd=ROOT, stderr=subprocess.PIPE,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        raise FileNotFoundError(
            f"Missing archive file. Save https://raw.githubusercontent.com/IamTian-Zi/MushroomNet/{SNAPSHOT}/{path} "
            f"to {local} or use a full Git clone."
        ) from exc


def archived_notebook(version: str) -> dict:
    if version not in {"0.9.2", "0.9.3", "0.9.4"}:
        raise ValueError(f"Unknown baseline {version}")
    path = f"results/v{version}/MushroomNet_v{version.replace('.', '_')}.ipynb"
    return json.loads(_read_snapshot(path, ROOT / path))


def report_template(name: str) -> str:
    """Read the original HTML used for one of the four archived GPU studies."""
    if name not in {"device", "parallel", "training", "dispatch"}:
        raise ValueError(f"Unknown GPU report {name}")
    filename = f"{name}_report.html"
    local = ROOT / "docs/report-templates" / filename
    data = _read_snapshot(f"benchmarks/{filename}", local)
    return data.decode("utf8").replace("\r\n", "\n")
