"""Download and load the raw UCI HAR inertial signals."""
import io
import urllib.request
import zipfile

import numpy as np
import pandas as pd

from .config import CACHE_DIR, DATA_DIR, DATA_URL, DATASET_DIR

# The 9 raw signals, in sorted file order of "Inertial Signals/*.txt".
SIGNALS = ["body_acc_x", "body_acc_y", "body_acc_z",
           "body_gyro_x", "body_gyro_y", "body_gyro_z",
           "total_acc_x", "total_acc_y", "total_acc_z"]
SHAPES = {"train": (7352, 9, 128), "test": (2947, 9, 128)}


def download():
    """Download and extract the dataset once. Returns the 'UCI HAR Dataset' folder."""
    if (DATASET_DIR / "train" / "X_train.txt").exists():
        return DATASET_DIR
    zip_path = DATA_DIR / "uci_har.zip"
    if not zip_path.exists():
        print(f"Downloading {DATA_URL} ...")
        part = DATA_DIR / "uci_har.zip.part"   # so an interrupted download is never reused
        urllib.request.urlretrieve(DATA_URL, part)
        part.replace(zip_path)
    # The download is a zip that contains "UCI HAR Dataset.zip".
    with zipfile.ZipFile(zip_path) as outer:
        inner = zipfile.ZipFile(io.BytesIO(outer.read("UCI HAR Dataset.zip")))
    with inner:
        members = [m for m in inner.namelist() if not m.startswith("__MACOSX")]
        inner.extractall(DATA_DIR, members=members)
    return DATASET_DIR


def load(split):
    """Return X (n, 9, 128), y (n,) with labels 1..6, subject (n,) for 'train' or 'test'.

    The channels of X follow SIGNALS. Cached as cache/raw_{split}.npz.
    """
    cache = CACHE_DIR / f"raw_{split}.npz"
    if not cache.exists():
        folder = download() / split
        files = sorted((folder / "Inertial Signals").glob("*.txt"))
        assert [f.name.replace(f"_{split}.txt", "") for f in files] == SIGNALS
        X = np.stack([pd.read_csv(f, sep=r"\s+", header=None).to_numpy() for f in files], axis=1)
        y = pd.read_csv(folder / f"y_{split}.txt", header=None)[0].to_numpy()
        subject = pd.read_csv(folder / f"subject_{split}.txt", header=None)[0].to_numpy()
        np.savez_compressed(cache, X=X, y=y, subject=subject)
    d = np.load(cache)
    X, y, subject = d["X"], d["y"], d["subject"]
    assert X.shape == SHAPES[split] and y.shape == subject.shape == (len(X),)
    return X, y, subject
