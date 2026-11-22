# Group 23 — UCI HAR foundation

Shared code for our project on UCI HAR (Human Activity Recognition Using Smartphones):
data loading, feature engineering, models and evaluation. Explanation methods are built on
top of this and live elsewhere. The public interface is described in [docs/FOUNDATION.md](docs/FOUNDATION.md); all
design choices and their rationale are in [docs/DECISIONS.md](docs/DECISIONS.md).

## Key design choices
- **Split:** the official subject split (21 train / 9 test subjects, disjoint). All tuning and CV
  use GroupKFold(5) on subject; the test set is used only for the final evaluation.
- **Features:** 15 signals (9 raw, gravity x/y/z = total − body acc, 3 magnitudes) × 33 features
  (22 catch22, 6 statistics, 5 relative Welch band powers). The spec's "12 signals" did not match
  its own list, so we followed the list. Constant/NaN columns are decided on train only, which
  removes 6 constant columns and leaves 489.
- **Tuning:** `max_features` × `min_samples_leaf`, searched with 100-tree forests for speed; the
  final 500-tree RF is refit on all training data. The RF on the 561 provided features reuses the
  same settings, so the comparison is about the feature sets.
- **Caution for attribution methods:** the five band-power columns of a signal sum to 1, so they
  are perfectly collinear.
- **Reproducibility:** `SEED = 42` everywhere; slow steps are cached and rebuilt automatically when
  missing.

## Results (test set)
| Model | Accuracy | Macro-F1 |
|---|---|---|
| Most frequent | 0.1822 | 0.0514 |
| LogReg (our features) | 0.9464 | 0.9464 |
| RF (our features) | 0.9237 | 0.9230 |
| RF (561 provided features) | 0.9257 | 0.9236 |

Main RF GroupKFold(5) CV accuracy on train: 0.9192 ± 0.0458.

## Run in Google Colab
1. Open `notebooks/00_foundation.ipynb` in Colab (fresh runtime, free CPU is enough).
2. Set `REPO_URL` in the first code cell to this repository's clone URL.
3. *Runtime → Run all.*

The notebook clones the repo, installs aeon with `pip install -q --no-deps aeon==1.6.0 deprecated==3.0.0`,
and uses Colab's preinstalled numpy/pandas/scikit-learn/etc. It prints the library versions it uses,
so they can be compared with `requirements.txt`. Reinstalling the pinned numpy in
Colab would force a runtime restart, so the notebook does not do that.

## Run locally

### Mac/Linux
```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -q --no-deps aeon==1.6.0 deprecated==3.0.0
pytest -q tests
jupyter nbconvert --to notebook --execute --inplace notebooks/00_foundation.ipynb
```

### Windows (PowerShell)
```bash
python -m venv .venv; .\.venv\Scripts\activate
pip install -r requirements.txt
pip install -q --no-deps aeon==1.6.0 deprecated==3.0.0
pytest -q tests
jupyter nbconvert --to notebook --execute --inplace notebooks/00_foundation.ipynb
```

## Run time
Measured from an empty `data/` and `cache/`, limited to 2 CPU threads (Apple M-series laptop):
**134 s (2.2 min)** for the full notebook. Most of that is model training including tuning (74 s)
and cross-validation (39 s). Free Colab CPUs are slower, so expect roughly 5–8 min there.
With a warm cache a re-run takes seconds. Tests take about 2 s once the raw data is cached.

On macOS (Accelerate BLAS) numpy 2.0 prints spurious `divide by zero encountered in matmul`
warnings for the logistic regression. We checked that the results are finite and match a non-BLAS
computation; the warnings do not appear with OpenBLAS (Colab, Linux).

## Layout
```
src/
  config.py      SEED=42, paths, URL, CLASS_NAMES, set_seed()
  data.py        download(), load(split), SIGNALS
  features.py    make_features(X), get_features(split), feature_groups(columns)
  provided.py    get_provided(split), provided_names(), provided_group(name), provided_groups()
  model.py       train_main / train_baselines / train_provided / get_models, cv_main, evaluate
notebooks/00_foundation.ipynb   end-to-end run, results table, figures
tests/test_foundation.py        fast interface checks (pytest)
figures/                        fig01_confusion_main.png, fig02_per_class_f1.png
docs/                           FOUNDATION.md (interface), DECISIONS.md (design decisions)
data/   (created) downloaded zip + extracted dataset     -- git-ignored
cache/  (created) parquet / npz / joblib caches          -- git-ignored
```
Delete `cache/` (or pass `force=True`) to rebuild everything.
