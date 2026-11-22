# Design decisions

This file records the choices made while building the foundation. Most of them were judgement calls
where the spec left room or did not cover the case. Each entry says what we chose, why, and where it
lives in the code. If you change one of these, update this file and [FOUNDATION.md](FOUNDATION.md).

## Data

**D1. Signal order.** The 9 raw signals are read from `Inertial Signals/*.txt` in sorted file
order: `body_acc_x/y/z, body_gyro_x/y/z, total_acc_x/y/z`. `load()` asserts this order.
*Where:* `SIGNALS` in `src/data.py`.

**D2. Download and extraction.** The UCI zip contains a second zip, `UCI HAR Dataset.zip`. We
extract only that inner zip and skip its `__MACOSX/` entries. The download is first saved as
`uci_har.zip.part` and renamed when complete, so an interrupted download is never reused.
*Where:* `download()` in `src/data.py`.

**D3. Raw-array cache.** Parsing the text files is slow, so `load()` also caches the arrays as
`cache/raw_{split}.npz`. The spec did not ask for this. *Where:* `load()` in `src/data.py`.

**D4. Official split only.** We use the official subject split: 21 train subjects and 9 test
subjects, which do not overlap (checked in the tests). All tuning and CV use GroupKFold(5) on
subject. The test set is never used for tuning.

## Features

**D5. 15 signals, not 12.** The spec says "Signals (12)", but its own list adds up to 15:
9 raw + `gravity_x/y/z` + 3 magnitudes. We followed the list. If the group decides on 12, edit the
one constant. *Where:* `FEATURE_SIGNALS` in `src/features.py`.

**D6. Derived signals.** `gravity_{x,y,z} = total_acc − body_acc`. Each magnitude is the Euclidean
norm over x, y and z of `body_acc`, `body_gyro` or `total_acc`.

**D7. catch22 settings.** We use aeon `Catch22` with its defaults, including `outlier_norm=True`,
which z-normalises each series before the features are computed. As a result, catch22 describes
the *shape* of a signal, and its level and spread are covered by the stats family. Column names use
aeon's short names (e.g. `dfa`, `acf_timescale`). catch22 runs single-process (aeon's default); it
is fast enough (a few seconds for all data) and avoids multiprocessing issues on Windows.

**D8. Stats definitions.** `std` is the population std (ddof=0). `iqr` is the 75th minus the 25th
percentile, with numpy's default linear interpolation. `energy` is the mean of x². That is the
mean, not the sum, so it does not depend on window length.

**D9. Band power.** We use relative Welch power at fs = 50 Hz with one 128-sample Hann segment
(`nperseg=128`, giving 0.39 Hz frequency bins) and scipy's default constant detrending. We chose a
single segment over shorter ones so that the 0–1 Hz band contains more than one bin. Bands are
half-open, [lo, hi), except the last one, [15, 25], which includes the Nyquist bin. Each band is
divided by the total power from 0 to 25 Hz, so the five values sum to 1 per signal. This makes the
five bandpower columns of a signal perfectly collinear. That is harmless for an RF, but keep it in
mind for linear models and attribution methods.

**D10. Dropping columns on train only.** Columns that are constant or contain NaN/inf are found on
the training split and dropped from both splits, so train and test always have identical columns.
If the test split ever had NaN/inf in a kept column, `get_features()` stops with an error
instead of silently patching the data. This does not happen with the current features. Currently 6 columns are dropped because they
are constant: `gravity_{x,y,z}__high_fluctuation` and `gravity_{x,y,z}__periodicity`. That leaves
489 = 15 × 33 − 6 columns. *Where:* `get_features()` in `src/features.py`.

**D11. Using `make_features` on new data.** `make_features(X)` always returns all 495 columns and
drops nothing; dropping happens only in `get_features()`. To apply it to new or perturbed windows
(e.g. for explanation methods), use `make_features(X)[get_features("train").columns]`.

## Provided 561 features

**D12. Making names unique.** `features.txt` contains 561 names but only 477 distinct ones. The
first occurrence keeps its name. Later repeats get `__dup1`, `__dup2`, and so on, in file order.

**D13. Families.** In `provided_group()`, the first matching rule wins: `angle(...)` → `angle`; any
name ending in `Mag` → `*Mag`, in both domains (`tBodyAccMag` and `fBodyAccMag`); any other `f...`
name → `fBody*`; otherwise the exact time-domain prefix (`tBodyAcc`, `tBodyAccJerk`, `tGravityAcc`,
`tBodyGyro`, `tBodyGyroJerk`). The second element of the result is the domain: `time`, `frequency`
or `angle`. All 561 names map; the tests assert this.

## Models

**D14. Tuning.** The grid is `max_features ∈ {sqrt, 0.1}` × `min_samples_leaf ∈ {1, 3}`, searched
with GroupKFold(5) on subject. To stay within the Colab time budget, the search uses 100-tree forests.
The final model is then refit with 500 trees on the full training set. Selected:
`max_features="sqrt"`, `min_samples_leaf=3`. The four grid scores lie within 0.004 of each other,
so the choice matters little. *Where:* `train_main()` in `src/model.py`.

**D15. `train_main` takes `groups`.** The spec gives `train_main(F, y)`, but GroupKFold needs the
subject IDs, so the signature is `train_main(F, y, groups)`.

**D16. The provided-feature RF reuses the main RF's settings.** It is not tuned separately. This
keeps the comparison about the feature sets and saves run time.

**D17. Baselines.** `DummyClassifier(most_frequent)`, and `StandardScaler` + `LogisticRegression`
(lbfgs, `max_iter=5000`, default C = 1, not tuned). Both are trained on our features.

**D18. CV of the main model.** `cv_main()` runs GroupKFold(5) on subject with the full 500-tree
model and the selected settings. It does not reuse the 100-tree tuning scores. GroupKFold without
shuffling is deterministic, so there is nothing to seed there.

**D19. `get_models()`.** One call trains, or loads from cache, all four models. It is the intended
entry point for teammates. The spec did not ask for it.

## Reproducibility and environment

**D20. Seeding.** `SEED = 42` is passed as `random_state` to every RF and to LogisticRegression.
`set_seed()` also seeds Python's and numpy's global random generators.

**D21. Caching.** Everything slow is cached in `cache/`: raw arrays (npz), features and provided
features (parquet), models and CV results (joblib). Any missing cache file is rebuilt automatically.
To rebuild, delete `cache/` or pass `force=True`. Caches are not invalidated when code changes, so
**delete `cache/` after changing feature or model code.**

**D22. Versions in Colab.** `requirements.txt` pins the versions we tested with on Python 3.12.
In Colab the notebook installs only `aeon==1.6.0` and `deprecated==3.0.0` with `--no-deps`.
Everything else (including `wrapt`, which `deprecated` needs) uses Colab's preinstalled versions,
because reinstalling numpy in Colab forces a runtime restart. The notebook prints the versions it
actually uses, so they can be compared with `requirements.txt`.

**D23. Getting the code into Colab.** A fresh Colab runtime has no project files, so the notebook
clones the repo from `REPO_URL` into `/content/Group_23`, which must be filled in once the repo is
pushed. Locally the notebook is run from `notebooks/`, so `src/` is in the parent folder.

**D24. Parallelism.** Only the random forests run in parallel (`n_jobs=-1`, threads, so it
works the same on macOS, Linux and Windows). Grid search and CV run their folds one after
another, so the cores are never oversubscribed.

**D25. Spurious macOS warnings.** On macOS, numpy 2.0 with Apple's Accelerate maths library prints
`divide by zero encountered in matmul` warnings for the logistic regression. We checked that the
outputs are finite and match a calculation that bypasses that library. We do not suppress these
warnings, because suppressing them globally could hide real ones.

## Figures

**D26. Figure choices.** fig01 is the main RF's test confusion matrix, normalised per row (each row
shows recall per true class), with a single-hue colour scale and the values printed in each cell.
fig02 shows per-class test F1 as grouped bars for all 4 models, with a fixed colour order and a
legend.
