"""Project-wide constants: seed, paths, dataset URL and class names."""
import random
from pathlib import Path

import numpy as np

SEED = 42
CHECK_SEED = 43   # second seed, only for robustness checks (D11)

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"                     # downloaded zip + extracted dataset
DATASET_DIR = DATA_DIR / "UCI HAR Dataset"
CACHE_DIR = ROOT / "cache"                   # parquet / npz / joblib caches
FIG_DIR = ROOT / "figures"

DATA_URL = ("https://archive.ics.uci.edu/static/public/240/"
            "human+activity+recognition+using+smartphones.zip")

FS = 50       # sampling rate in Hz
N_JOBS = -1   # cores used by the random forests

CLASS_NAMES = {1: "WALKING", 2: "WALKING_UPSTAIRS", 3: "WALKING_DOWNSTAIRS",
               4: "SITTING", 5: "STANDING", 6: "LAYING"}
LABELS = list(CLASS_NAMES)                      # [1, ..., 6]
LABEL_NAMES = list(CLASS_NAMES.values())        # names in label order

for _d in (DATA_DIR, CACHE_DIR, FIG_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def set_seed(seed=SEED):
    """Seed python's and numpy's global random generators."""
    random.seed(seed)
    np.random.seed(seed)
