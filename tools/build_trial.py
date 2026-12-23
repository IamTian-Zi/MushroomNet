"""Bundle verified Windows or Linux release wheels as a local pip-installable ZIP."""
import argparse
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
VERSION = "1.0.0rc2"
NAME = f"MushroomNet-{VERSION}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--linux", action="store_true")
    linux = parser.parse_args().linux
    folder = ROOT / "dist" / f"pypi-{VERSION}"
    manifest = ROOT / "results" / VERSION / "SHA256SUMS.txt"
    bundle_name = NAME + ("-linux-x86_64" if linux else "")
    expected = {name: digest for digest, name in
                (line.split() for line in manifest.read_text(encoding="ascii").splitlines())}
    files = {
        "LICENSE": (ROOT / "LICENSE").read_bytes(),
        "pyproject.toml": (
            b'[build-system]\nrequires = []\nbuild-backend = "backend"\nbackend-path = ["."]\n'
        ),
        "README.txt": (ROOT / "tools/trial" / ("LINUX.txt" if linux else "README.txt")).read_bytes(),
        "backend.py": (ROOT / "tools/trial/backend.py").read_bytes(),
        "examples/quickstart.py": (ROOT / "examples/quickstart.py").read_bytes(),
        "docs/API.md": (ROOT / "docs/API.md").read_bytes(),
    }
    for minor in range(10, 15):
        tag = f"cp3{minor}"
        platform = "manylinux_*_x86_64" if linux else "win_amd64"
        path, = folder.glob(f"mushroomnet-{VERSION}-{tag}-{tag}-{platform}.whl")
        name = path.name
        wheel = path.read_bytes()
        if sha256(wheel).hexdigest() != expected[name]:
            raise ValueError(f"Release checksum mismatch for {name}")
        files[f"wheels/{name}"] = wheel
    files["SHA256SUMS.txt"] = "".join(
        f"{sha256(data).hexdigest()}  {name}\n" for name, data in files.items()
    ).encode("ascii")
    output = ROOT / "dist" / f"{bundle_name}.zip"
    with ZipFile(output, "w", ZIP_DEFLATED) as bundle:
        for name, data in files.items():
            bundle.writestr(f"{bundle_name}/{name}", data)
    with ZipFile(output) as bundle:
        if bundle.testzip() is not None:
            raise ValueError("Trial archive verification failed")
    print(output.name, output.stat().st_size, sha256(output.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
