# MushroomNet 1.1.0 release checks

[PyPI](https://pypi.org/project/mushroomnet/1.1.0/) · [SHA-256 manifest](SHA256SUMS.txt) · [Installation matrix](matrix.json) · [CPU comparison](../v1.1/README.md)

## What changed

The C++ CPU core can project 32 Kenyon cells at once on supported x86-64 systems. It uses integer sums only when a shared power-of-two scale preserves every input exactly. Other inputs retain ordered double-precision accumulation. Existing Python calls and checkpoint formats still work. PyTorch remains optional.

In the Windows Digits benchmark, median single-image latency fell from 44.5 to 14.0 µs with identical active cells and class scores. Batch throughput and arbitrary floating-point features have different trade-offs. See the [raw timings](../v1.1/comparison.json) and [reproduction script](../../benchmarks/cpu_v11.py). The benchmark used a prepublication wheel. The release was rebuilt from the same inference code with updated package metadata.

## Installation matrix

All ten wheels were built from one source archive. Each wheel was installed in a clean environment and checked with `pip check`, the [smoke test](../../tools/smoke.py) and the tests included in the source archive. Each environment passed 148 tests and skipped one. The Linux packages were checked and repaired with auditwheel. All 11 files passed Twine's strict checks and the [package inspection](../../tools/check_release.py).

| Platform | Standard CPython | Wheel count |
| --- | --- | ---: |
| Windows x64 | 3.10 through 3.14 | 5 |
| Linux x86-64, glibc 2.31 or later | 3.10 through 3.14 | 5 |

The [48 homing trials](homing/trials.csv) from the Windows CPython 3.10 wheel matched the [1.0.0 records](../1.0.0/homing/trials.csv) byte for byte. The trained model arrived in 24 out of 24 trials and empty memory arrived in none. This release check covers CPU execution. CUDA and macOS were not tested.

## PyPI installation

The [Windows CPython 3.14.8 test](pypi-Windows-3.14.8.json) installed 1.1.0 and NumPy from PyPI without PyTorch. The quickstart returned `[0, 1, 0, 1]`. All 48 trials matched, with zero difference in final distance.

The public index listed exactly the 11 files in the local manifest with matching SHA-256 digests. The [verification script](../../tools/verify_pypi_install.py) creates a clean environment and checks an unpinned, cache-free install against the manifest. It also tests inference, checkpoint loading and the homing simulation.

```sh
python -m pip install --upgrade mushroomnet
python -c "import mushroomnet as mn; print(mn.__version__)"
```
