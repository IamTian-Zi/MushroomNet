# MushroomNet 1.0 · CPU benchmark

[Raw measurements](cpu/cpu.json) · [Benchmark script](../../benchmarks/cpu_profile.py) · [Homing trials](homing/trials.csv)

## What fits in 150,000 bytes?

The **same model** produced the size, latency and accuracy figures below. Each input is a flattened 8 × 8 float32 image divided by 16. Of 5,000 Kenyon cells, 25–50 are selected per write. In practice, about 28 cells are selected per image on average. Repeated binary writes can leave associations unchanged. The projection and memory are allocated up front. A single pass over 1,437 examples requires no replay buffer.

| Component | Calculation | Bytes |
| --- | --- | ---: |
| Projection indices | 5,000 cells × 10 inputs × 2 bytes | 100,000 |
| Binary associations | 5,000 cells × 10 labels × 1 byte | 50,000 |
| Total from `stats()["storage_bytes"]` | Before and after training | 150,000 |

150,000 bytes is **146.5 KiB**. The process working set after timing was **34.6–34.7 MiB** across three fresh Windows processes, including the Python runtime, NumPy, input data and timing samples. The storage_bytes counter covers the model arrays only. Temporary arrays, allocator overhead, the operating system and other applications have separate costs. More cells, counts, decay, named groups and replay buffers change memory use.

## How quickly does a prediction return?

On an Intel Core i7-1160G7 with Windows 11, the median was **42.5 µs** and the 95th percentile was **74.5 µs**. Each fresh process warmed up with 100 calls and then timed 10 passes over its 360 held-out images. Each interval brackets one Python `predict` call, including C++ projection, selection and score readout. Each call takes one prepared vector. Acquisition, normalization, choosing a label and control actions are outside the interval. No batching, GPU or PyTorch was used. Timing varies with hardware and system load.

Raw nanoseconds for the 10,800 calls are in [seed 123](cpu/latency-123.csv), [seed 456](cpu/latency-456.csv) and [seed 789](cpu/latency-789.csv).

## What did it recognize?

We reused the three stratified 80/20 splits from the [classification study](../v0.9/runs.csv). Training order and wiring are seeded. Each split has 360 held-out examples. Test sets can overlap across splits. The score is top-1 classification with no rejection policy. Argmax chooses the lowest class index on ties.

| Seed | Correct | Tied maximum | Correct with unique winner | 1-NN correct |
| --- | ---: | ---: | ---: | ---: |
| 123 | 334 | 34 | 311 | 354 |
| 456 | 329 | 37 | 303 | 355 |
| 789 | 332 | 45 | 301 | 360 |
| Mean rate | **92.13%** | 10.74% | **84.72%** | **98.98%** |

The nearest-neighbor baseline retained the training data and scored higher. MushroomNet's benefit here is its fixed allocation for ungrouped learning and immediate updates. These results cover small grayscale digits. They do not estimate performance on arbitrary images or the reliability of automatic rejection.

## Reproduce

Use CPython 3.14.8, NumPy 2.5.5 and scikit-learn 1.10.0 for the original environment. The measurements used 1.0.0rc2 with the same learning and prediction implementation as 1.0.0. The parent prepares the data and computes the baseline. Each worker loads only NumPy and MushroomNet alongside the standard library.

```sh
python -m pip install . scikit-learn
python -I benchmarks/cpu_profile.py build/cpu-recheck
python -m mushroomnet.visual_homing --output build/homing-recheck
```

The separate homing demonstration uses a two-label memory in a simulated landmark scene. It reached the target in 24 of 24 cases after 192 training frames. The empty control reached it in 0 of 24. The Digits timing and accuracy above belong to the ten-label classifier.

## Release checks

[Clean installation matrix](matrix.json) · [SHA-256 manifest](SHA256SUMS.txt)

All ten x86-64 wheels passed dependency checks, smoke tests and the packaged suite in isolated environments. Each run had 131 passes and one optional PyTorch skip. This covers Windows and Linux (glibc 2.31+) with standard CPython 3.10–3.14. The Windows CPython 3.14 source installation passed the same checks. In a separate Windows environment with PyTorch, the 1.0.0 wheel passed 325 tests with 49 skips. No CUDA performance measurement was repeated for this release.

The [1.0.0 homing records](homing/trials.csv) and [training frames](homing/frames.csv) match the rc2 CSV files byte for byte. The final source archive includes a wording update to the Chinese migration guide after the wheel builds. No compilation inputs or package files changed. The source archive and all wheels passed strict Twine and license checks.

## PyPI installation

[PyPI 1.0.0](https://pypi.org/project/mushroomnet/1.0.0/) serves the ten wheels and one source archive listed in the [SHA-256 manifest](SHA256SUMS.txt). The [fresh installation record](pypi-Windows-3.14.8.json) includes the downloaded wheel URL and its verified digest.

All 11 files were downloaded from PyPI and their SHA-256 digests matched the release manifest. The [public installation checks](https://github.com/IamTian-Zi/MushroomNet/actions/runs/51330748803) passed on Ubuntu with CPython 3.12 and Windows with CPython 3.14. The local WSL connection timed out during TLS negotiation, so the online Linux check ran on the GitHub-hosted Ubuntu runner.

The [verification script](../../tools/verify_pypi_install.py) creates a new environment without NumPy, PyTorch or MushroomNet, disables pip caches and configuration, then runs `pip install mushroomnet` without a version pin. It checks the installed wheel against the manifest before importing it. On local Windows, pip installed MushroomNet 1.0.0 and NumPy 2.5.5. The smoke test exercised binary, count and decay learning, image batches, save/load, further updates and selective forgetting. All 48 homing trials matched the reference outcomes.
