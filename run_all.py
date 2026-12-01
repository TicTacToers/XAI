"""Run all group notebooks in order, in one go: the 'one documented command' of the brief (section 6.3).

Usage, from the repository root:

    python run_all.py            # run 00 -> 04, outputs saved into each notebook
    python run_all.py --fresh    # first delete cache/ so everything is recomputed (use this for the official run)

In Colab: `!git clone -q https://github.com/TicTacToers/XAI.git`, `%cd XAI`, `!python run_all.py --fresh`.
Each notebook runs in its own fresh Python session, as its owner tested it. The run stops at the first error.
"""
import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

NOTEBOOKS = ["00_foundation.ipynb", "01_q1.ipynb", "02_q2.ipynb", "02b_q2_check.ipynb",
             "03_q3.ipynb", "04_extra.ipynb"]

ROOT = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fresh", action="store_true", help="delete cache/ before running")
    a = ap.parse_args()

    if a.fresh and (ROOT / "cache").exists():
        shutil.rmtree(ROOT / "cache")
        print("deleted cache/")

    env = dict(os.environ, PYTHONUTF8="1")   # same text encoding on Windows as on Linux/macOS/Colab
    times, t_all = {}, time.time()
    for name in NOTEBOOKS:
        print(f"running notebooks/{name} ...", flush=True)
        t = time.time()
        r = subprocess.run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute",
                            "--inplace", "--ExecutePreprocessor.timeout=-1", name],
                           cwd=ROOT / "notebooks", env=env)
        times[name] = time.time() - t
        if r.returncode != 0:
            print(f"FAILED in notebooks/{name} after {times[name]:.0f} s; later notebooks were not run.")
            sys.exit(r.returncode)
        print(f"  done in {times[name]:.0f} s", flush=True)

    print("\nRun time per notebook:")
    for name, s in times.items():
        print(f"  {name:22s} {s:6.0f} s ({s / 60:.1f} min)")
    total = time.time() - t_all
    print(f"  {'total':22s} {total:6.0f} s ({total / 60:.1f} min)")


if __name__ == "__main__":
    main()
