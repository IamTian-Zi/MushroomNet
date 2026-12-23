"""Exercise trial archive selection without requiring a second host OS."""
import hashlib
from types import SimpleNamespace

import pytest

from tools.trial import backend


@pytest.fixture
def trial(tmp_path, monkeypatch):
    (tmp_path / "wheels").mkdir()
    (tmp_path / "output").mkdir()
    monkeypatch.setattr(backend, "__file__", str(tmp_path / "backend.py"))

    def setup(system, platform, libc="glibc 2.31", version=(3, 12), free_threaded=False):
        monkeypatch.setattr(backend, "sys", SimpleNamespace(
            implementation=SimpleNamespace(name="cpython"),
            version_info=SimpleNamespace(major=version[0], minor=version[1])))
        monkeypatch.setattr(backend, "sysconfig", SimpleNamespace(
            get_platform=lambda: system,
            get_config_var=lambda key: free_threaded and key == "Py_GIL_DISABLED"))
        monkeypatch.setattr(backend, "os", SimpleNamespace(confstr=lambda _: libc))
        sums = []
        for minor in range(10, 15):
            tag = f"cp3{minor}"
            wheel = tmp_path / "wheels" / f"mushroomnet-1.0.0rc1-{tag}-{tag}-{platform}.whl"
            wheel.write_bytes(tag.encode())
            sums.append(f"{hashlib.sha256(wheel.read_bytes()).hexdigest()}  wheels/{wheel.name}")
        (tmp_path / "SHA256SUMS.txt").write_text("\n".join(sums), encoding="ascii")
        return tmp_path / "output"

    return setup


@pytest.mark.parametrize("system,target", [
    ("win-amd64", "win_amd64"), ("linux-x86_64", "manylinux_2_31_x86_64")])
@pytest.mark.parametrize("minor", range(10, 15))
def test_select_matching_wheel(trial, system, target, minor):
    output = trial(system, target, version=(3, minor))
    name = backend.build_wheel(output)
    assert (output / name).read_bytes() == f"cp3{minor}".encode()


@pytest.mark.parametrize("opts", [
    {"libc": "glibc 2.30"}, {"libc": None}, {"version": (3, 9)},
    {"free_threaded": True}, {"system": "linux-aarch64"}, {"system": "win-amd64"}])
def test_unsupported_platform(trial, opts):
    output = trial(platform="manylinux_2_31_x86_64",
                   **{"system": "linux-x86_64", **opts})
    with pytest.raises(RuntimeError):
        backend.build_wheel(output)
    assert not list(output.iterdir())


def test_damaged_wheel(trial):
    output = trial("linux-x86_64", "manylinux_2_31_x86_64")
    next((output.parent / "wheels").glob("*cp312*")).write_bytes(b"truncated")
    with pytest.raises(RuntimeError, match="checksum"):
        backend.build_wheel(output)
