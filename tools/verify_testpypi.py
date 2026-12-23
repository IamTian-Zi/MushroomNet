"""Compare PyPI or TestPyPI with the local manifest and pip-install in a fresh venv."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import urllib.request
import venv

ROOT = Path(__file__).resolve().parents[1]


def verify(version, production=False):
    index = "pypi.org" if production else "test.pypi.org"
    host = "files.pythonhosted.org" if production else "test-files.pythonhosted.org"
    label = "pypi" if production else "testpypi"
    record = ROOT / "results" / version
    hashes = {name: digest for digest, name in
              (line.split() for line in (record / "SHA256SUMS.txt").read_text().splitlines())}
    url = f"https://{index}/pypi/mushroomnet/{version}/json"
    with urllib.request.urlopen(url, timeout=30) as response:
        release = json.load(response)
    files = {item["filename"]: item["digests"]["sha256"] for item in release["urls"]}
    if not files or hashes != files:
        raise ValueError("package index files or SHA-256 digests differ from local artifacts")
    if release["info"]["license_expression"] != "Apache-2.0":
        raise ValueError("package index is missing the Apache-2.0 declaration")
    print(f"{index} verified {len(files)} files including license metadata")
    with tempfile.TemporaryDirectory() as work:
        folder = Path(work)
        env = venv.EnvBuilder(with_pip=True)
        env.create(folder / "env")
        executable = folder / "env" / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")

        def run(*args, **opts):
            return subprocess.run([executable, "-I", *args], cwd=work, check=True, **opts)

        pip = ["-m", "pip", "--isolated", "--disable-pip-version-check"]
        run(*pip, "install", "--index-url", "https://pypi.org/simple/",
            "--only-binary=:all:", "numpy>=1.23")
        # Verify the wheel against the reviewed local hashes before importing it.
        req = folder / "release.txt"
        req.write_text(f"mushroomnet=={version} " +
                       " ".join("--hash=sha256:" + digest for digest in hashes.values()))
        run(*pip, "install", "--index-url", f"https://{index}/simple/",
            "--only-binary=:all:", "--no-cache-dir", "--no-deps", "--require-hashes",
            "--report", "install.json", "-r", req)
        download, = json.loads((folder / "install.json").read_text(encoding="utf8"))["install"]
        info = download["download_info"]
        if not info["url"].startswith(f"https://{host}/"):
            raise ValueError("Unexpected package index download host")
        run(*pip, "check")
        check = run(ROOT / "tools/smoke.py", version, capture_output=True, text=True)
        print(check.stdout)
        result = json.loads(check.stdout.splitlines()[-1])
        result[label] = url
        result.update(wheel_url=info["url"], verified_files=len(files),
                      sha256=info["archive_info"]["hashes"]["sha256"], pip_check="passed")
        out = record / f'{label}-{result["os"]}-{result["python"]}.json'
        out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version")
    parser.add_argument("--production", action="store_true")
    args = parser.parse_args()
    verify(args.version, args.production)
