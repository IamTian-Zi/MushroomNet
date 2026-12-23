"""Read historical benchmark inputs without running cells or downloading code."""

import json
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]
# Last main snapshot with the original, versioned Colab notebooks.
SNAPSHOT = "be433b7e740665c720818eb530526be4e48ade92"


def archived_notebook(version: str) -> dict:
    """Prefer an explicit local copy, then the immutable copy in Git history."""
    if version not in {"0.9.2", "0.9.3", "0.9.4"}:
        raise ValueError(f"Unknown baseline {version}")
    path = f"results/v{version}/MushroomNet_v{version.replace('.', '_')}.ipynb"
    local = ROOT / path
    if local.is_file():
        return json.loads(local.read_bytes())
    try:
        data = subprocess.check_output(
            ["git", "cat-file", "blob", f"{SNAPSHOT}:{path}"],
            cwd=ROOT, stderr=subprocess.PIPE,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        raise FileNotFoundError(
            f"Missing baseline. Save https://iamtian-zi.github.io/MushroomNet/{path} "
            f"to {local} or use a full Git clone."
        ) from exc
    return json.loads(data)
