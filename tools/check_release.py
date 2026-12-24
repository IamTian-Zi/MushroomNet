"""Check a dedicated release directory before upload. Uses stdlib only."""
import argparse
from email.parser import BytesParser
import hashlib
from pathlib import Path
import tarfile
import zipfile


def require(condition, message):
    if not condition:
        raise ValueError(message)


def metadata(data, version):
    msg = BytesParser().parsebytes(data)
    require(msg["Name"] == "mushroomnet" and msg["Version"] == version, "wrong release")
    require(msg["Requires-Python"] == ">=3.10", "Python floor changed")
    require(msg["License-Expression"] == "Apache-2.0", "missing SPDX license")
    require(msg.get_all("License-File") == ["LICENSE"], "missing license metadata")
    if version in ("1.0.0", "1.1.0", "1.1.1", "1.1.2", "1.2.0", "1.3.0", "1.3.1", "1.3.2", "1.4.0"):
        require(msg["Author"] == msg["Maintainer"] == "IamTian-Zi", "missing author")
        require("Development Status :: 5 - Production/Stable" in msg.get_all("Classifier", []),
                "incorrect release classifier")
        require("Homepage, https://iamtian-zi.github.io/MushroomNet/" in
                msg.get_all("Project-URL", []), "missing homepage")
    deps = msg.get_all("Requires-Dist", [])
    require([dep for dep in deps if ";" not in dep] == ["numpy>=1.23"], deps)
    extras = {"torch", "test", "experiments"}
    if version in ("1.2.0", "1.3.0", "1.3.1", "1.3.2", "1.4.0"):
        extras.add("video")
        require(any(d.startswith("opencv-python-headless") and "video" in d for d in deps), deps)
    require(set(msg.get_all("Provides-Extra", [])) == extras, deps)
    require(msg["Description-Content-Type"] == "text/markdown", "missing Markdown description")
    return sorted(deps)


def check(folder, version):
    license_text = (Path(__file__).resolve().parents[1] / "LICENSE").read_bytes()
    require(hashlib.sha256(license_text).hexdigest() ==
            "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30",
            "Apache-2.0 text differs from the official copy")
    prefix = f"mushroomnet-{version}"
    source = folder / (prefix + ".tar.gz")
    wheels = sorted(folder.glob("*.whl"))
    require(source.is_file() and wheels, "missing sdist or wheel")
    files = [source, *wheels]
    require(set(folder.iterdir()) == set(files), "unexpected file in release directory")
    with tarfile.open(source) as archive:
        names = set()
        for item in archive:
            require(item.isfile() and item.name.startswith(prefix + "/"), item.name)
            name = item.name.split("/", 1)[1]
            require(name.split("/")[0] in {"CMakeLists.txt", "pyproject.toml", "bindings", "LICENSE",
                    "docs", "examples", "include", "python", "src", "tests", "tools", "PKG-INFO"}
                    and ".." not in name and "__pycache__" not in name
                    and not name.endswith((".pyc", ".pyd", ".so", ".dll", ".exe")), name)
            names.add(name)
        for required in ("docs/API.md", "examples/quickstart.py", "tools/smoke.py",
                         "CMakeLists.txt", "bindings/module.cpp", "src/mushroom_body.cpp"):
            require(required in names, required)
        require(archive.extractfile(prefix + "/LICENSE").read() == license_text, "sdist LICENSE")
        deps = metadata(archive.extractfile(prefix + "/PKG-INFO").read(), version)
        package = {name[7:]: archive.extractfile(prefix + "/" + name).read()
                   for name in names if name.startswith("python/mushroomnet/")}
        for asset in ("__init__.py", "parallel.cu", "topk_filter.cuh", "homing_report.html"):
            require("mushroomnet/" + asset in package, asset)
        if version in ("1.2.0", "1.3.0", "1.3.1", "1.3.2", "1.4.0"):
            require("mushroomnet/stream.py" in package, "missing video streaming module")
        if version in ("1.3.2", "1.4.0"):
            require("mushroomnet/dual.py" in package, "missing dual memory module")
            require("mushroomnet/local.py" in package, "missing local memory module")
        if version == "1.4.0":
            require("mushroomnet/calibration.py" in package, "missing calibration module")
    for wheel in wheels:
        require(wheel.name.startswith(prefix + "-cp"), wheel.name)
        with zipfile.ZipFile(wheel) as archive:
            require(archive.testzip() is None, wheel.name)
            info = prefix + ".dist-info/"
            require(archive.read(info + "licenses/LICENSE") == license_text, f"{wheel.name} LICENSE")
            require(metadata(archive.read(info + "METADATA"), version) == deps, wheel.name)
            entries = archive.namelist()
            require(sum(n.startswith("mushroomnet/_core.") and n.endswith((".pyd", ".so"))
                        for n in entries) == 1, "expected one native extension")
            for name, data in package.items():
                require(archive.read(name) == data, f"source mismatch in {wheel.name}: {name}")
            for name in entries:
                require(name.startswith((info, "mushroomnet/", "mushroomnet.libs/"))
                        and ".." not in name and "__pycache__" not in name, name)
    for f in files:
        print(hashlib.sha256(f.read_bytes()).hexdigest(), " " + f.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("version")
    args = parser.parse_args()
    check(args.folder, args.version)
