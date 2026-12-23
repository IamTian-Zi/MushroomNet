# Contributing to MushroomNet

Start with a small example that shows what you want to change. For a bug, include expected and actual scores, operating system, Python and package versions, the memory rule, seed and device. Use synthetic data. Remove credentials, private notebook links and identifying paths from logs.

## Build from a checkout

Use CPython 3.10 or newer with its development headers, a C++17 compiler, CMake 3.18 or newer and Node.js for the JavaScript reference test. On Windows, use a Visual Studio developer shell with the C++ workload. Create a virtual environment with `python -m venv .venv`. Activate it with `.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in bash.

```sh
python -m pip install ".[test]"
python -I examples/quickstart.py
python -m pytest -q
```

Reinstall after changes to the bindings, Python package or core. To exercise the optional adapter, install a PyTorch build appropriate for the machine and run `python examples/torch_dataset.py` and the suite again. CUDA checks require compatible hardware. Report skipped checks when describing results.

## Build the native library and example

```sh
cmake -S . -B build/native -DMUSHROOMNET_BUILD_EXAMPLES=ON
cmake --build build/native --config Release
ctest --test-dir build/native -C Release --output-on-failure
```

The [example](examples/online.cpp) learns two labels and checks the same 2-to-1 overlap as the [Python guide](docs/API.en.md). The executable is called `mushroomnet_online`. Multi-configuration generators put it under `Release`.

## Reproduce historical benchmarks

Use the [archived notebooks](https://github.com/IamTian-Zi/MushroomNet/tree/gh-pages/results) for comparisons that require a specific historical native core. A full clone can read the original notebook inputs from local Git history. For a shallow clone or source ZIP, save the matching notebook under its original path, such as `results/v0.9.4/MushroomNet_v0_9_4.ipynb`. The benchmark scripts check the extracted sources before use.

Seven experiment templates live in `docs/report-templates/`. The v0.9.2–v0.9.5 GPU reports read their original templates from local Git history. In a shallow clone or source ZIP, download the required `device_report.html`, `parallel_report.html`, `training_report.html` or `dispatch_report.html` from the [archived benchmarks](https://github.com/IamTian-Zi/MushroomNet/tree/be433b7e740665c720818eb530526be4e48ade92/benchmarks) into `docs/report-templates/`. The error message includes the exact file URL. Generated HTML and benchmark notebooks are ignored in `results/` on the main branch.

## Review a change

- Keep data order, tie breaking, seed and memory state fixed when comparing two implementations. Include a regression test for behavior changes. For performance claims, record the hardware, input distribution, dimensions, batch size and synchronization method.
- Update the [English guide](docs/API.en.md) and [Chinese guide](docs/API.md) together for public API changes. Python snippets in the English guide run in order.
- Keep raw measurements and reproducible scripts on `main`. Publish the homepage, prototype, rendered reports and self-contained benchmark notebooks on [gh-pages](https://github.com/IamTian-Zi/MushroomNet/tree/gh-pages). Follow the preview instructions on that branch. Include linked data files when publishing a report.
- Open a focused pull request describing the change and the tests you ran. By submitting a contribution, you agree to license it under the project's [Apache License 2.0](LICENSE).

The test workflow checks pull requests. Package verification is a separate manual workflow. Neither workflow uploads packages to a package index.
