"""Run python benchmarks/cpu_v112.py OLD_TARGET NEW_TARGET OUTPUT_DIRECTORY.

Measure real-valued features with train-only standardization, then repeat the
original Digits / 16 control. Keep the same splits, models and timing protocol.
"""
from pathlib import Path
import sys

from cpu_v111 import run


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    old, new, dest = map(Path, sys.argv[1:])
    for scenario in ("standardized", "digits"):
        run(old, new, dest / (scenario + ".json"), baseline="1.1.1",
            candidate="1.1.2", scenario=scenario)
