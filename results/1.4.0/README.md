# MushroomNet 1.4.0 release checks

[PyPI release](https://pypi.org/project/mushroomnet/1.4.0/) · [SHA-256 manifest](SHA256SUMS.txt) · [Installation matrix](matrix.json) · [Classification results](../v1.4/README.md)

Upgrade with `python -m pip install -U mushroomnet`. The release includes a source archive and ten wheels for standard CPython 3.10 through 3.14 on Windows x64 and Linux x86-64 with glibc 2.31 or newer. PyPI reported the same filenames and SHA-256 digests as the local manifest for all eleven artifacts.

## Before upload

Each wheel was installed in a clean environment and passed dependency and smoke checks. The Windows runs included the classification example and the Linux runs included the optional OpenCV tests. The test counts below apply to each interpreter separately.

| Platform | Wheels | Passed per wheel | Skipped per wheel |
|---|---:|---:|---:|
| Windows x64 | 5 | 348 | 24 |
| Linux x86-64 | 5 | 368 | 4 |

All distributions passed the project checks for metadata, license and contents, followed by strict Twine checks.

## After upload

- [Windows 3.14.8](pypi-Windows-3.14.8.json) installed the unpinned package from PyPI with caching disabled in a new virtual environment. The selected version was 1.4.0.
- [Linux 3.12.14](pypi-Linux-3.12.14.json) used the Linux wheel and NumPy downloaded from PyPI by Windows pip without a version pin. Direct connections from WSL to PyPI timed out during the TLS handshake. The downloaded wheel matched the release manifest and was installed offline in a new Linux virtual environment.

Both environments passed `pip check`, the quickstart, the [classification example](../../examples/classification.py) and all 48 [reference trials](homing/trials.csv) within the 1e-12 distance tolerance. NumPy was the only runtime dependency installed with MushroomNet.
