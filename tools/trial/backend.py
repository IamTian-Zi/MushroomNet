"""Select an existing release wheel for a local pip install of the trial ZIP."""
import hashlib
import os
from pathlib import Path
import shutil
import sys
import sysconfig


def build_wheel(wheel_directory, config_settings=None, metadata_directory=None):
    tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    root = Path(__file__).resolve().parent
    linux = any((root / "wheels").glob("*manylinux*.whl"))
    platform = "linux-x86_64" if linux else "win-amd64"
    if (sys.implementation.name != "cpython" or sysconfig.get_platform() != platform
            or sysconfig.get_config_var("Py_GIL_DISABLED") or sysconfig.get_config_var("Py_DEBUG")
            or tag not in ("cp310", "cp311", "cp312", "cp313", "cp314")):
        raise RuntimeError(
            f"This MushroomNet trial ZIP requires standard {platform} CPython 3.10-3.14. "
            "For other systems ask for the source distribution."
        )
    sums = (root / "SHA256SUMS.txt").read_text(encoding="ascii").splitlines()
    expected = {line.split()[1]: line.split()[0] for line in sums}
    wheel, = (root / "wheels").glob(f"mushroomnet-*-{tag}-{tag}-*.whl")
    if linux:
        # The primary manylinux tag is set by auditwheel for this interpreter.
        major, minor = wheel.name.split("-")[-1].split("_")[1:3]
        try:
            libc, version = os.confstr("CS_GNU_LIBC_VERSION").split()
        except (AttributeError, OSError, ValueError):
            libc, version = "", "0.0"
        if libc != "glibc" or tuple(map(int, version.split("."))) < (int(major), int(minor)):
            raise RuntimeError(f"This wheel requires Linux x86_64 with glibc >= {major}.{minor}.")
    digest = hashlib.sha256(wheel.read_bytes()).hexdigest()
    if digest != expected.get(f"wheels/{wheel.name}"):
        raise RuntimeError("MushroomNet wheel checksum failed. Obtain a fresh trial ZIP.")
    shutil.copyfile(wheel, Path(wheel_directory) / wheel.name)
    return wheel.name
