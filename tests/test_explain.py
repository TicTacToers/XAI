"""Fast checks of src/explain.py with tiny stub models (no cache or data needed)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.explain import (ale, grouped_importance, groups_by_family, groups_by_signal,  # noqa: E402
                         h_statistic, shap_importance, surrogate_tree)
from src.features import BANDPOWER, CATCH22, FEATURE_SIGNALS, STATS  # noqa: E402


class Threshold(BaseEstimator, ClassifierMixin):
    """P(class 1) rises linearly with column a1; column b is ignored."""
    classes_ = np.array([0, 1])

    def fit(self, X, y):
        return self

    def predict_proba(self, X):
        p = np.clip(X["a1"].to_numpy(), 0, 1)
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] > 0.5).astype(int)


def test_grouped_importance_shap():
    from sklearn.ensemble import RandomForestClassifier
    rng = np.random.default_rng(0)
    F = pd.DataFrame({"a1": rng.normal(size=400), "a2": rng.normal(size=400),
                      "b1": rng.normal(size=400), "b2": rng.normal(size=400)})
    y = (F["a1"] + F["a2"] > 0).astype(int).to_numpy()
    rf = RandomForestClassifier(n_estimators=30, random_state=0).fit(F, y)
    groups = {"a": ["a1", "a2"], "b": ["b1", "b2"]}
    imp = grouped_importance(rf, F, y, groups, n_samples=100)
    assert list(imp.columns) == ["group", "mean", "sem", "n_features"]
    assert list(imp["group"]) == ["a", "b"] and list(imp["n_features"]) == [2, 2]
    assert imp.loc[0, "mean"] > 5 * imp.loc[1, "mean"]
    assert imp.equals(grouped_importance(rf, F, y, groups, n_samples=100))


def test_group_helpers():
    columns = [f"{s}__{f}" for s in FEATURE_SIGNALS for f in CATCH22 + STATS + BANDPOWER]
    by_signal = groups_by_signal(columns)
    assert list(by_signal) == FEATURE_SIGNALS + ["orientation"]
    assert len(by_signal["orientation"]) == 6 * 33
    assert not any(c.startswith("total_acc_mag") for c in by_signal["orientation"])
    assert sum(len(v) for k, v in by_signal.items() if k != "orientation") == len(columns)
    by_family = groups_by_family(columns)
    assert {k: len(v) for k, v in by_family.items()} == {"catch22": 15 * 22, "stats": 15 * 6,
                                                         "bandpower": 15 * 5}


def test_ale_linear_model():
    rng = np.random.default_rng(0)
    F = pd.DataFrame({"a1": rng.uniform(0, 1, 500), "b": rng.normal(size=500)})
    edges, curve = ale(Threshold(), F, "a1", class_label=1, n_bins=10)
    assert len(edges) == len(curve)
    # P(1) = a1, so the ALE curve is a1 shifted to mean 0: slope 1
    assert np.allclose(np.diff(curve), np.diff(edges))
    assert abs(np.interp(F["a1"], edges, curve).mean()) < 0.02


class TwoFeature(BaseEstimator, ClassifierMixin):
    """P(class 1) = 0.5 + 0.2*a + 0.2*b (additive) or 0.5 + 0.25*a*b (pure interaction)."""
    classes_ = np.array([0, 1])

    def __init__(self, interaction=False):
        self.interaction = interaction

    def fit(self, X, y):
        return self

    def predict_proba(self, X):
        a, b = X["a"].to_numpy(), X["b"].to_numpy()
        p = 0.5 + 0.25 * a * b if self.interaction else 0.5 + 0.2 * a + 0.2 * b
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] > 0.5).astype(int)


def test_h_statistic():
    rng = np.random.default_rng(0)
    F = pd.DataFrame({"a": rng.uniform(-1, 1, 60), "b": rng.uniform(-1, 1, 60),
                      "c": rng.uniform(-1, 1, 60)})
    pair, total = h_statistic(TwoFeature(False), F, ["a", "b"], class_label=1)
    assert pair.loc["a", "b"] < 1e-10 and (total < 1e-10).all()
    pair, total = h_statistic(TwoFeature(True), F, ["a", "b"], class_label=1)
    assert pair.loc["a", "b"] > 0.9 and (total > 0.9).all()


def test_surrogate_and_shap_importance():
    rng = np.random.default_rng(0)
    F = pd.DataFrame({"a1": rng.uniform(size=300), "b": rng.uniform(size=300)})
    tree, fidelity = surrogate_tree(Threshold(), F, F, max_depth=1)
    assert fidelity == 1.0 and tree.tree_.feature[0] == 0          # splits on a1
    g = np.zeros((10, 2, 3)); g[:, 0, :] = 1.0
    imp = shap_importance(g, ["x", "y"])
    assert list(imp["group"]) == ["x", "y"] and imp.loc[0, "mean"] == 1 and imp.loc[1, "mean"] == 0
