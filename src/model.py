"""Models (main RF, baselines, RF on the provided features) and evaluation."""
import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.model_selection import GridSearchCV, GroupKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import CACHE_DIR, CHECK_SEED, LABEL_NAMES, LABELS, N_JOBS, SEED
from .data import load
from .features import get_features
from .provided import get_provided

PARAM_GRID = {"max_features": ["sqrt", 0.1], "min_samples_leaf": [1, 3]}
CV = GroupKFold(n_splits=5)


def make_rf(n_estimators=500, **params):
    return RandomForestClassifier(n_estimators=n_estimators, random_state=SEED, n_jobs=N_JOBS,
                                  **params)


def train_main(F, y, groups, force=False):
    """RF(500) on our features, tuned with GroupKFold(5) on subject. Cached.

    The grid search uses 100-tree forests for speed; the final 500-tree model is refit on all
    of F. The chosen parameters and the CV table are stored as model.tuning_.
    """
    path = CACHE_DIR / "model_main.joblib"
    if path.exists() and not force:
        return joblib.load(path)
    search = GridSearchCV(make_rf(n_estimators=100), PARAM_GRID, cv=CV, scoring="accuracy",
                          refit=False).fit(F, y, groups=groups)
    table = pd.DataFrame(search.cv_results_)[["params", "mean_test_score", "std_test_score"]]
    print(table.to_string(index=False))
    model = make_rf(**search.best_params_).fit(F, y)
    model.tuning_ = {"best_params": search.best_params_, "cv_results": table}
    joblib.dump(model, path, compress=3)
    return model


def train_provided(P, y, params, force=False):
    """The same RF (same parameters as the main model) on the 561 provided features. Cached."""
    path = CACHE_DIR / "model_provided.joblib"
    if path.exists() and not force:
        return joblib.load(path)
    model = make_rf(**params).fit(P, y)
    joblib.dump(model, path, compress=3)
    return model


def train_baselines(F, y, force=False):
    """{'most_frequent': DummyClassifier, 'logreg': StandardScaler + LogisticRegression}. Cached."""
    path = CACHE_DIR / "model_baselines.joblib"
    if path.exists() and not force:
        return joblib.load(path)
    models = {
        "most_frequent": DummyClassifier(strategy="most_frequent").fit(F, y),
        "logreg": make_pipeline(StandardScaler(),
                                LogisticRegression(max_iter=5000, random_state=SEED)).fit(F, y),
    }
    joblib.dump(models, path, compress=3)
    return models


def train_main_check(F, y, params, seed=CHECK_SEED, force=False):
    """The main RF retrained with the check seed (D11): same data and settings, only random_state differs.

    Cached, so the robustness checks of Q1, the Q2 check and Q3 share one forest instead of training
    their own copy.
    """
    path = CACHE_DIR / f"model_main_seed{seed}.joblib"
    if path.exists() and not force:
        return joblib.load(path)
    model = make_rf(**params).set_params(random_state=seed).fit(F, y)
    joblib.dump(model, path, compress=3)
    return model


def get_models(force=False):
    """Train (or load) all models: most_frequent, logreg, rf_main, rf_provided, and rf_main_seed43
    (the main RF retrained with the check seed, for the robustness checks)."""
    _, y, subject = load("train")
    F = get_features("train")
    main = train_main(F, y, subject, force)
    params = main.tuning_["best_params"]
    provided = train_provided(get_provided("train"), y, params, force)
    check = train_main_check(F, y, params, force=force)
    return {**train_baselines(F, y, force), "rf_main": main, "rf_provided": provided,
            f"rf_main_seed{CHECK_SEED}": check}


def cv_main(F, y, groups, params, force=False):
    """GroupKFold(5) accuracy of the 500-tree main RF: {'scores', 'mean', 'std'}. Cached."""
    path = CACHE_DIR / "cv_main.joblib"
    if path.exists() and not force:
        return joblib.load(path)
    scores = cross_val_score(make_rf(**params), F, y, groups=groups, cv=CV, scoring="accuracy")
    result = {"scores": scores, "mean": scores.mean(), "std": scores.std()}
    joblib.dump(result, path)
    return result


def evaluate(model, F, y):
    """accuracy, macro_f1, per_class (DataFrame: precision/recall/f1/support per class),
    confusion (6x6 counts, rows = true 1..6, columns = predicted 1..6) and y_pred."""
    y_pred = model.predict(F)
    p, r, f, s = precision_recall_fscore_support(y, y_pred, labels=LABELS, zero_division=0)
    return {
        "accuracy": accuracy_score(y, y_pred),
        "macro_f1": f1_score(y, y_pred, labels=LABELS, average="macro", zero_division=0),
        "per_class": pd.DataFrame({"precision": p, "recall": r, "f1": f, "support": s},
                                  index=LABEL_NAMES),
        "confusion": confusion_matrix(y, y_pred, labels=LABELS),
        "y_pred": np.asarray(y_pred),
    }
