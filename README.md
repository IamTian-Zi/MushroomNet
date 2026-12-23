# MushroomNet website and experiment archive

The [library and usage guides](https://github.com/IamTian-Zi/MushroomNet/tree/main) live on the main branch. This branch publishes the [project homepage](https://iamtian-zi.github.io/MushroomNet/), the [original JavaScript prototype](https://iamtian-zi.github.io/MushroomNet/prototype/) and [recorded experiments](results/).

Open `index.html` in a browser for a local preview. Run `python tools/site_assets.py` from this branch to rebuild the homepage data and banner from the 1.0.0 simulation report. Run `node prototype/trial.js` to replay the original prototype.

Keep the published report paths and archived Colab bundles stable. New reports should include any data files linked by the page. The historical notebooks embed versioned sources for comparison. For a current introduction, use the [quickstart notebook](https://github.com/IamTian-Zi/MushroomNet/blob/main/examples/MushroomNet.ipynb).

## Homepage

Open `?lang=en` or `?lang=zh` to preview either language. The canvas illustration is a schematic of the paired mushroom bodies of a honeybee, based on [Farris et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC6763189/). It illustrates signal flow. The flight plot uses recorded trials. The locally hosted [Manrope font](https://github.com/google/fonts/tree/main/ofl/manrope) is distributed under its [SIL Open Font License](assets/Manrope-OFL.txt).

## Reproduce the CPU comparison

Use a clean environment with CPU PyTorch, MushroomNet, NumPy and scikit-learn. The [recorded run](evidence/comparison.json) includes platform and package versions, three per-seed measurements for each model and all 21,600 prediction timings. Run the following from this branch in a separate output directory to preserve the original measurements.

```sh
mkdir mn-comparison
cd mn-comparison
python ../evidence/compare.py
```

Alternatively, download [compare.py](evidence/compare.py) into an empty directory and run `python compare.py` there. This writes `comparison.json` in the current directory. Setup, model creation and warm-up are outside the timed intervals. The CPU comparison uses per-example updates with one pass over Digits, a different protocol from the original release profile. The MLP uses PyTorch's inference mode at test time. Its working set includes the training runtime and optimizer. Model storage compares persistent projection and binary associations with MLP parameters. The website uses a fixed snapshot of the results so it can open offline.
