"""Fast checks of the shared interfaces. Run from the repo root: pytest -q"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import CACHE_DIR, SEED  # noqa: E402
from src.data import SIGNALS, load  # noqa: E402
from src.features import feature_groups, get_features, make_features  # noqa: E402
from src.provided import provided_group, provided_groups, provided_names  # noqa: E402


@pytest.fixture(scope="module")
def train():
    return load("train")


@pytest.fixture(scope="module")
def test():
    return load("test")


def test_shapes(train, test):
    assert SEED == 42
    assert train[0].shape == (7352, 9, 128) and train[1].shape == train[2].shape == (7352,)
    assert test[0].shape == (2947, 9, 128) and test[1].shape == test[2].shape == (2947,)
    assert set(train[1]) == set(test[1]) == {1, 2, 3, 4, 5, 6}


def test_signal_order():
    assert SIGNALS == ["body_acc_x", "body_acc_y", "body_acc_z", "body_gyro_x", "body_gyro_y",
                       "body_gyro_z", "total_acc_x", "total_acc_y", "total_acc_z"]


def test_subjects_disjoint(train, test):
    assert len(set(train[2])) == 21 and len(set(test[2])) == 9
    assert not set(train[2]) & set(test[2])


def test_make_features_small(train):
    F = make_features(train[0][:64])
    assert F.shape == (64, 15 * 33) and F.columns.is_unique
    assert np.isfinite(F.to_numpy()).all()
    assert {fam for _, fam in feature_groups(F.columns).values()} == {"catch22", "stats", "bandpower"}
    assert "body_acc_x__bp_1_3hz" in F.columns


@pytest.mark.skipif(not (CACHE_DIR / "features_test.parquet").exists(),
                    reason="feature cache not built yet (run the notebook)")
def test_cached_features():
    F_train, F_test = get_features("train"), get_features("test")
    assert len(F_train) == 7352 and len(F_test) == 2947
    assert list(F_train.columns) == list(F_test.columns) and F_train.columns.is_unique
    assert np.isfinite(F_train.to_numpy()).all() and np.isfinite(F_test.to_numpy()).all()


def test_provided_names_unique_and_mapped():
    names = provided_names()
    assert len(names) == len(set(names)) == 561
    groups = provided_groups(names)
    assert len(groups) == 561
    assert {d for _, d in groups.values()} == {"time", "frequency", "angle"}
    assert provided_group("tBodyAccJerk-mean()-X") == ("tBodyAccJerk", "time")
    assert provided_group("fBodyAccMag-mean()") == ("*Mag", "frequency")
    assert provided_group("angle(X,gravityMean)") == ("angle", "angle")
