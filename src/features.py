"""Hand-crafted features from the raw signals: catch22 + stats + relative Welch band power."""
import numpy as np
import pandas as pd
from aeon.transformations.collection.feature_based import Catch22
from aeon.transformations.collection.feature_based._catch22 import feature_names_short
from scipy.signal import welch

from .config import CACHE_DIR, FS
from .data import SIGNALS, load

# 15 signals: the 9 raw ones, gravity = total_acc - body_acc, and 3 magnitudes.
FEATURE_SIGNALS = SIGNALS + ["gravity_x", "gravity_y", "gravity_z",
                             "body_acc_mag", "body_gyro_mag", "total_acc_mag"]

CATCH22 = list(feature_names_short)
STATS = ["mean", "std", "min", "max", "iqr", "energy"]
BANDS = [(0, 1), (1, 3), (3, 8), (8, 15), (15, 25)]  # Hz
BANDPOWER = [f"bp_{lo}_{hi}hz" for lo, hi in BANDS]
FAMILIES = {**{f: "catch22" for f in CATCH22},
            **{f: "stats" for f in STATS},
            **{f: "bandpower" for f in BANDPOWER}}


def expand_signals(X):
    """Raw windows (n, 9, 128) -> {signal: (n, 128)} for all 15 FEATURE_SIGNALS."""
    s = {name: X[:, i, :] for i, name in enumerate(SIGNALS)}
    for ax in "xyz":
        s[f"gravity_{ax}"] = s[f"total_acc_{ax}"] - s[f"body_acc_{ax}"]
    for base in ["body_acc", "body_gyro", "total_acc"]:
        s[f"{base}_mag"] = np.sqrt(s[f"{base}_x"] ** 2 + s[f"{base}_y"] ** 2 + s[f"{base}_z"] ** 2)
    return s


def stats(x):
    q25, q75 = np.percentile(x, [25, 75], axis=1)
    return np.column_stack([x.mean(1), x.std(1), x.min(1), x.max(1), q75 - q25, (x ** 2).mean(1)])


def bandpower(x):
    """Share of the Welch power in each band; the last band also includes 25 Hz."""
    f, p = welch(x, fs=FS, nperseg=x.shape[1], axis=1)  # one 128-sample window, 0.39 Hz bins
    out = []
    for lo, hi in BANDS:
        in_band = (f >= lo) & ((f < hi) | (hi == BANDS[-1][1]))
        out.append(p[:, in_band].sum(axis=1) / p.sum(axis=1))
    return np.column_stack(out)


def make_features(X):
    """Raw windows (n, 9, 128) -> DataFrame with all 15 x 33 "{signal}__{feature}" columns.

    No columns are dropped here; use F[get_features("train").columns] to match the models.
    """
    blocks, names = [], []
    for sig, x in expand_signals(X).items():
        blocks += [Catch22().fit_transform(x[:, None, :]), stats(x), bandpower(x)]
        names += [f"{sig}__{f}" for f in CATCH22 + STATS + BANDPOWER]
    return pd.DataFrame(np.hstack(blocks), columns=names)


def feature_groups(columns):
    """Map each "{signal}__{feature}" column to (signal, family)."""
    groups = {}
    for c in columns:
        sig, feat = c.split("__")
        groups[c] = (sig, FAMILIES[feat])
    return groups


def get_features(split, force=False):
    """Features for 'train' or 'test', cached as cache/features_{split}.parquet.

    Columns that are constant or contain NaN/inf on the train split are dropped from both
    splits, so train and test always have the same columns.
    """
    paths = {s: CACHE_DIR / f"features_{s}.parquet" for s in ["train", "test"]}
    if force or not all(p.exists() for p in paths.values()):
        print("Building feature cache ...")
        F_train = make_features(load("train")[0])
        nonfinite = F_train.columns[~np.isfinite(F_train).all()].tolist()
        constant = [c for c in F_train.columns[F_train.nunique() <= 1] if c not in nonfinite]
        print(f"Dropping {len(nonfinite)} NaN/inf column(s): {nonfinite}")
        print(f"Dropping {len(constant)} constant column(s): {constant}")
        F_train = F_train.drop(columns=nonfinite + constant)
        F_test = make_features(load("test")[0])[F_train.columns]
        assert np.isfinite(F_test).all().all(), "test features contain NaN/inf"
        F_train.to_parquet(paths["train"])
        F_test.to_parquet(paths["test"])
        print(f"{F_train.shape[1]} feature columns")
    return pd.read_parquet(paths[split])
