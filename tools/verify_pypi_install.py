"""Test the unpinned user install against the official PyPI release in a new venv."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import urllib.request
import venv

ROOT = Path(__file__).resolve().parents[1]


def check_trials(actual, expected):
    def rows(path):
        with path.open(newline="", encoding="utf8") as src:
            return list(csv.DictReader(src))

    a, b = rows(actual), rows(expected)
    assert len(a) == len(b) == 48
    distances = []
    for row, ref in zip(a, b):
        distances.append(abs(float(row.pop("final_distance")) - float(ref.pop("final_distance"))))
        assert row == ref
    assert max(distances) < 1e-12
    return {"matched_trials": len(a), "max_distance_delta": max(distances),
            "trained_arrivals": sum(r["trained"] == r["arrived"] == "True" for r in a),
            "empty_arrivals": sum(r["trained"] == "False" and r["arrived"] == "True" for r in a)}


class IndexLag(RuntimeError):
    """An incomplete release listing or an older stable wheel during publication."""


def check_wheel(package, version, hashes):
    actual = package["metadata"]["version"]
    wheel = package["download_info"]
    name = wheel["url"].rsplit("/", 1)[-1]
    if actual != version:
        msg = f"Unpinned pip install selected {actual}, expected {version} ({name})"
        # Retry only older stable versions. A newer version or a malformed
        # report indicates an incorrect target and should fail immediately.
        if (all(part.isdecimal() for v in (actual, version) for part in v.split("."))
                and tuple(map(int, actual.split("."))) < tuple(map(int, version.split(".")))):
            raise IndexLag(msg)
        raise ValueError(msg)
    if not name.endswith(".whl") or name not in hashes:
        raise ValueError(f"Unexpected distribution for {version}: {name}")
    if wheel["archive_info"]["hashes"]["sha256"] != hashes[name]:
        raise ValueError(f"SHA-256 mismatch for {name}")
    return name


def verify(version):
    # Each attempt uses a fresh venv. Never pin or reuse a prior installation.
    for delay in (15, 30, 60, 0):
        try:
            return verify_once(version)
        except IndexLag as exc:
            if not delay:
                raise
            print(f"{exc}. Retrying in {delay}s with a fresh environment.", flush=True)
            time.sleep(delay)


def verify_once(version):
    record = ROOT / "results" / version
    hashes = {name: digest for digest, name in
              (line.split() for line in (record / "SHA256SUMS.txt").read_text().splitlines())}
    url = f"https://pypi.org/pypi/mushroomnet/{version}/json"
    with urllib.request.urlopen(url, timeout=30) as response:
        release = json.load(response)
    files = {item["filename"]: item["digests"]["sha256"] for item in release["urls"]}
    assert release["info"]["license_expression"] == "Apache-2.0"
    assert not any(item["yanked"] for item in release["urls"])
    if files.items() < hashes.items():
        raise IndexLag(f"PyPI lists {len(files)} of {len(hashes)} expected files")
    if not files or files != hashes:
        raise ValueError("Unexpected PyPI files or SHA-256 mismatch against release manifest")
    print(f"Verified {len(files)} PyPI files against the release manifest.", flush=True)
    with tempfile.TemporaryDirectory() as work:
        folder = Path(work)
        venv.EnvBuilder(with_pip=True).create(folder / "env")
        bin_dir = folder / "env" / ("Scripts" if os.name == "nt" else "bin")
        python = bin_dir / ("python.exe" if os.name == "nt" else "python")
        pip = bin_dir / ("pip.exe" if os.name == "nt" else "pip")
        env = {k: v for k, v in os.environ.items() if not k.upper().startswith(("PIP_", "PYTHON"))}
        env.update(PIP_CONFIG_FILE=os.devnull, PIP_NO_CACHE_DIR="1", PYTHONNOUSERSITE="1",
                   PIP_DISABLE_PIP_VERSION_CHECK="1", PIP_REPORT=str(folder / "install.json"))

        def run(*args, **opts):
            return subprocess.run(args, check=True, cwd=folder, env=env, **opts)

        run(python, "-I", "-c", "import importlib.util as u; assert all(u.find_spec(n) is None "
            "for n in ('numpy','mushroomnet','torch'))")
        run(pip, "install", "mushroomnet")
        packages = json.loads((folder / "install.json").read_text(encoding="utf8"))["install"]
        installed = {item["metadata"]["name"].lower(): item for item in packages}
        assert "numpy" in installed and "torch" not in installed
        assert all(item["download_info"]["url"].startswith("https://files.pythonhosted.org/")
                   for item in packages)
        wheel = installed["mushroomnet"]["download_info"]
        name = check_wheel(installed["mushroomnet"], version, hashes)
        run(pip, "check")
        check = run(python, "-I", ROOT / "tools/smoke.py", version, capture_output=True, text=True)
        print(check.stdout, flush=True)
        result = json.loads(check.stdout.splitlines()[-1])
        run(python, "-I", "-m", "mushroomnet.visual_homing", "--output", "demo")
        assert (folder / "demo/report.html").is_file()
        result.update(command="pip install mushroomnet", pypi=url, verified_files=len(files),
                      wheel_url=wheel["url"], sha256=hashes[name], pip_check="passed",
                      installed=sorted(installed), cache_enabled=False,
                      homing=check_trials(folder / "demo/trials.csv", record / "homing/trials.csv"))
        output = json.dumps(result, indent=2) + "\n"
        if os.environ.get("GITHUB_STEP_SUMMARY"):
            with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf8") as summary:
                summary.write("```json\n" + output + "```\n")
        else:
            out = record / f'pypi-{result["os"]}-{result["python"]}.json'
            out.write_text(output, encoding="utf8")
        print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version", help="Expected version after unpinned installation")
    if not __debug__:
        parser.error("Run with assertions enabled")
    verify(parser.parse_args().version)
