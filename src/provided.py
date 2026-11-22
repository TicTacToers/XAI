"""The 561 features that ship with UCI HAR (X_train.txt / X_test.txt)."""
import re

import pandas as pd

from .config import CACHE_DIR
from .data import download

PROVIDED_FAMILIES = ["tBodyAcc", "tGravityAcc", "tBodyAccJerk", "tBodyGyro",
                     "tBodyGyroJerk", "*Mag", "fBody*", "angle"]


def provided_names():
    """The 561 names from features.txt made unique: repeats get __dup1, __dup2, ..."""
    raw = pd.read_csv(download() / "features.txt", sep=" ", header=None)[1].tolist()
    assert len(raw) == 561 and len(set(raw)) == 477
    counts, names = {}, []
    for n in raw:
        k = counts.get(n, 0)
        names.append(n if k == 0 else f"{n}__dup{k}")
        counts[n] = k + 1
    return names


def provided_group(name):
    """Name -> (family, domain). family in PROVIDED_FAMILIES, domain in time/frequency/angle.

    '*Mag' covers magnitude signals in both domains (tBodyAccMag, fBodyAccMag, ...);
    'fBody*' covers the other frequency-domain features.
    """
    if name.startswith("angle("):
        return "angle", "angle"
    domain = {"t": "time", "f": "frequency"}[name[0]]
    signal = re.split(r"[-(]", name)[0]          # e.g. "tBodyAccJerk-mean()-X" -> "tBodyAccJerk"
    if signal.endswith("Mag"):
        return "*Mag", domain
    if domain == "frequency":
        return "fBody*", domain
    assert signal in PROVIDED_FAMILIES, name
    return signal, domain


def provided_groups(columns=None):
    """{name: (family, domain)} for the given columns (default: all 561)."""
    return {c: provided_group(c) for c in (columns if columns is not None else provided_names())}


def get_provided(split):
    """(n, 561) DataFrame with unique column names, cached as cache/provided_{split}.parquet."""
    path = CACHE_DIR / f"provided_{split}.parquet"
    if not path.exists():
        X = pd.read_csv(download() / split / f"X_{split}.txt", sep=r"\s+", header=None)
        X.columns = provided_names()
        X.to_parquet(path)
    return pd.read_parquet(path)
