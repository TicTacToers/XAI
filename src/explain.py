"""Explanation helpers (course methods only): feature groups, SHAP (cached TreeSHAP, group sums,
global importance, and the shared grouped_importance), surrogate decision tree, Friedman's
H-statistic and 1-D ALE."""
import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

from .config import CACHE_DIR, SEED
from .features import FEATURE_SIGNALS, feature_groups


# ---------------------------------------------------------------- feature groups

def groups_by_signal(columns):
    """{signal: [columns]} in FEATURE_SIGNALS order, plus an extra, overlapping group "orientation".

    "orientation" holds all columns of gravity_x/y/z and total_acc_x/y/z. These carry the same
    orientation information (gravity = total_acc - body_acc), so on their own each one looks less
    important than the information it carries. total_acc_mag is left out: a magnitude does not
    depend on orientation.
    """
    signal_of = {c: sig for c, (sig, _) in feature_groups(columns).items()}
    groups = {s: [c for c in columns if signal_of[c] == s] for s in FEATURE_SIGNALS}
    groups = {s: cols for s, cols in groups.items() if cols}
    axes = [f"{s}_{ax}" for s in ["gravity", "total_acc"] for ax in "xyz"]
    groups["orientation"] = [c for c in columns if signal_of[c] in axes]
    return groups


def groups_by_family(columns):
    """{family: [columns]} for the families catch22, stats and bandpower."""
    family_of = {c: fam for c, (_, fam) in feature_groups(columns).items()}
    return {f: [c for c in columns if family_of[c] == f] for f in ["catch22", "stats", "bandpower"]}


# ---------------------------------------------------------------- SHAP

def tree_shap(model, F, name):
    """TreeSHAP values (n, n_features, n_classes) for a tree model, cached as cache/shap_{name}.joblib.

    Uses shap.TreeExplainer with its default tree_path_dependent algorithm (no background data).
    The cache is keyed only by `name`; delete it when the model or the rows change.
    """
    path = CACHE_DIR / f"shap_{name}.joblib"
    if not path.exists():
        values = shap.TreeExplainer(model).shap_values(F)
        joblib.dump(np.asarray(values, dtype=np.float32), path, compress=3)
    return joblib.load(path)


def group_shap(values, columns, groups):
    """Sum SHAP values over the columns of each group: (n, n_features, k) -> (n, n_groups, k).

    Summing before taking |.| is valid because SHAP values are additive.
    """
    index = {c: i for i, c in enumerate(columns)}
    return np.stack([values[:, [index[c] for c in cols], :].sum(axis=1)
                     for cols in groups.values()], axis=1)


def shap_importance(grouped, names):
    """Global importance from grouped SHAP values (n, n_groups, n_classes).

    Per window: mean over class outputs of |group SHAP|. Returns a DataFrame
    [group, mean, sem] (sem = standard error over windows), sorted by mean (descending).
    """
    per_window = np.abs(grouped).mean(axis=2)                       # (n, n_groups)
    return (pd.DataFrame({"group": list(names), "mean": per_window.mean(axis=0),
                          "sem": per_window.std(axis=0, ddof=1) / np.sqrt(len(per_window))})
            .sort_values("mean", ascending=False, ignore_index=True))


# ---------------------------------------------------------------- surrogate tree

def surrogate_tree(model, F_fit, F_eval, max_depth=3, seed=SEED):
    """Global surrogate: a decision tree trained to mimic model.predict on F_fit.

    Returns (tree, fidelity), where fidelity = share of rows of F_eval on which the tree and
    the model predict the same class.
    """
    tree = DecisionTreeClassifier(max_depth=max_depth, random_state=seed)
    tree.fit(F_fit, model.predict(F_fit))
    fidelity = float(np.mean(tree.predict(F_eval) == model.predict(F_eval)))
    return tree, fidelity


# ---------------------------------------------------------------- H-statistic

def _partial_dependence(model, F, cols, k, chunk=25):
    """Centred PD of P(class index k) at every row of F, for the columns `cols` jointly.

    For row i: the mean prediction over all rows b of F, with F[cols] set to row i's values.
    Uses F itself as the background data (n x n predictions, computed in chunks).
    """
    X = F.to_numpy()
    idx = [F.columns.get_loc(c) for c in cols]
    n = len(X)
    out = np.empty(n)
    for start in range(0, n, chunk):
        rows = np.arange(start, min(start + chunk, n))
        big = np.tile(X, (len(rows), 1))
        big[:, idx] = np.repeat(X[rows][:, idx], n, axis=0)
        p = model.predict_proba(pd.DataFrame(big, columns=F.columns))[:, k]
        out[rows] = p.reshape(len(rows), n).mean(axis=1)
    return out - out.mean()


def h_statistic(model, F, features, class_label):
    """Friedman's H-statistic for P(class_label), estimated on the rows of F (Friedman & Popescu, 2008).

    Returns (pairwise, total):
    - pairwise: DataFrame (features x features) of H^2_jk = share of the variance of the joint
      2-feature PD that is due to the interaction between j and k;
    - total: Series of H^2_j = share of the prediction's variance due to interactions of j with
      all other features.
    Cost: with p features, 2p + p(p-1)/2 partial dependences of len(F)^2 predictions each,
    so keep F small (a few hundred rows).
    """
    k = list(model.classes_).index(class_label)
    f = model.predict_proba(F)[:, k]
    f = f - f.mean()
    pd_j = {j: _partial_dependence(model, F, [j], k) for j in features}
    total = {}
    for j in features:
        pd_rest = _partial_dependence(model, F, [c for c in F.columns if c != j], k)
        total[j] = np.sum((f - pd_j[j] - pd_rest) ** 2) / np.sum(f ** 2)
    pairwise = pd.DataFrame(np.nan, index=features, columns=features)
    for a, j in enumerate(features):
        for l in features[a + 1:]:
            pd_jl = _partial_dependence(model, F, [j, l], k)
            pairwise.loc[j, l] = pairwise.loc[l, j] = (
                np.sum((pd_jl - pd_j[j] - pd_j[l]) ** 2) / np.sum(pd_jl ** 2))
    return pairwise, pd.Series(total)


# ---------------------------------------------------------------- ALE

def ale(model, F, feature, class_label, n_bins=20):
    """First-order ALE of P(class_label) for one feature (Apley & Zhu, 2020).

    Bins are quantiles of F[feature]. For each window, the prediction change from moving the
    feature from the lower to the upper edge of its bin is averaged per bin, accumulated, and
    centred so that the mean effect over the data is 0.

    Returns (edges, ale_at_edges), both of length n_bins_used + 1.
    """
    x = F[feature].to_numpy()
    edges = np.unique(np.quantile(x, np.linspace(0, 1, n_bins + 1)))
    bin_of = np.clip(np.searchsorted(edges, x, side="left") - 1, 0, len(edges) - 2)
    k = list(model.classes_).index(class_label)
    lower, upper = F.copy(), F.copy()
    lower[feature], upper[feature] = edges[bin_of], edges[bin_of + 1]
    diff = model.predict_proba(upper)[:, k] - model.predict_proba(lower)[:, k]
    counts = np.bincount(bin_of, minlength=len(edges) - 1)
    local = np.bincount(bin_of, weights=diff, minlength=len(edges) - 1) / np.maximum(counts, 1)
    curve = np.concatenate([[0.0], np.cumsum(local)])
    mid = (curve[:-1] + curve[1:]) / 2
    return edges, curve - np.sum(mid * counts) / counts.sum()


# ---------------------------------------------------------------- shared tool for the team

def grouped_importance(model, F, y, groups, n_samples=300, seed=SEED):
    """Grouped SHAP importance of a tree model, for any feature set (our features, the 561 provided
    ones, BasicMotions).

    TreeSHAP (tree_path_dependent) on a stratified sample of n_samples rows of (F, y) (all rows if
    F is smaller); per group, mean over rows and class outputs of |sum of the group's SHAP values|.

    Returns a DataFrame [group, mean, sem, n_features], sorted by mean (descending);
    sem = standard error over the sampled rows.
    """
    rows = np.arange(len(F))
    if n_samples < len(F):
        rows = np.sort(train_test_split(rows, train_size=n_samples, stratify=y, random_state=seed)[0])
    values = np.asarray(shap.TreeExplainer(model).shap_values(F.iloc[rows]))
    imp = shap_importance(group_shap(values, F.columns, groups), groups)
    imp["n_features"] = imp["group"].map({g: len(cols) for g, cols in groups.items()})
    return imp
