"""Q2 helpers: wrong predictions, counterfactuals (the smallest feature change that flips a
prediction), rules for physical plausibility, and a counterfactual in the raw signal (rotating
the phone). Local SHAP explanations use tree_shap / group_shap from src/explain.py.

Feature names follow "{signal}__{feature}" (see docs/FOUNDATION.md)."""
import numpy as np
import pandas as pd

from .data import SIGNALS


# ---------------------------------------------------------------- small helpers

def _check_names(F):
    cols = pd.Index(F.columns)
    if not cols.is_unique:
        raise ValueError(f"duplicate feature names: {sorted(set(cols[cols.duplicated()]))[:5]}")


def _proba(model, A, cols):
    """Predicted probabilities for a 2-D array of feature vectors (one model call)."""
    return model.predict_proba(pd.DataFrame(np.atleast_2d(A), columns=cols))


def _margin(P, ti):
    """P(target) minus the largest other probability; > 0 means the model predicts the target."""
    return P[:, ti] - np.delete(P, ti, axis=1).max(axis=1)


# ---------------------------------------------------------------- which windows are wrong

def misclassified(model, F, y, subject=None):
    """One row per wrong prediction: row (position in F), true, pred, p_true, p_pred, subject."""
    _check_names(F)
    y = np.asarray(y)
    classes = np.asarray(model.classes_)
    P = model.predict_proba(F)
    pred = classes[P.argmax(axis=1)]
    rows = np.flatnonzero(pred != y)
    col_true = np.array([np.flatnonzero(classes == c)[0] for c in y[rows]], dtype=int)
    return pd.DataFrame({
        "row": rows, "true": y[rows], "pred": pred[rows],
        "p_true": P[rows, col_true] if len(rows) else np.array([]),
        "p_pred": P[rows].max(axis=1) if len(rows) else np.array([]),
        "subject": np.asarray(subject)[rows] if subject is not None else -1})


def pick_cases(errors, true, pred):
    """Three windows of one confusion: the most confident mistake, a typical one, the closest call.

    'Confident' = P(predicted class) - P(true class); 'typical' is the median of that margin.
    """
    e = errors[(errors["true"] == true) & (errors["pred"] == pred)].copy()
    e["margin"] = e["p_pred"] - e["p_true"]
    e = e.sort_values(["margin", "row"], ascending=[False, True]).reset_index(drop=True)
    if len(e) == 0:
        return e.assign(case=[])
    keep, seen = [], set()
    for name, p in {"most confident": 0, "typical": len(e) // 2, "closest call": len(e) - 1}.items():
        if p not in seen:
            seen.add(p)
            keep.append(e.iloc[[p]].assign(case=name))
    return pd.concat(keep, ignore_index=True)


# ---------------------------------------------------------------- counterfactual

def mad_scale(F):
    """Median absolute deviation (MAD) per feature: the unit of the MAD-L1 distance
    (Wachter et al., 2017; Lecture 5). As in the lecture, a feature with MAD = 0 gets its mean
    absolute deviation from the median instead; a constant feature gets 1."""
    _check_names(F)
    A = F.to_numpy(dtype=float)
    dev = np.abs(A - np.median(A, axis=0))
    mad, mean_dev = np.median(dev, axis=0), dev.mean(axis=0)
    return pd.Series(np.where(mad > 0, mad, np.where(mean_dev > 0, mean_dev, 1.0)), index=F.columns)


def donor_pool(model, F_ref, y_ref, target):
    """Real reference windows of class `target` that the model also predicts as `target`."""
    keep = (np.asarray(y_ref) == target) & (np.asarray(model.predict(F_ref)) == target)
    return F_ref[keep]


def _first_valid(model, cols, ti, x, step, n=64, refine=32, margin=0.0):
    """Smallest t in (0, 1] for which x + t * step is predicted as the target: a grid of n
    values, then a finer grid inside the interval before the first hit."""
    ts = np.linspace(0, 1, n + 1)[1:]
    ok = _margin(_proba(model, x[None, :] + ts[:, None] * step[None, :], cols), ti) > margin
    if not ok.any():
        return None
    k = int(np.argmax(ok))
    fine = np.linspace(0.0 if k == 0 else ts[k - 1], ts[k], refine + 1)[1:]
    ok2 = _margin(_proba(model, x[None, :] + fine[:, None] * step[None, :], cols), ti) > margin
    return float(fine[int(np.argmax(ok2))]) if ok2.any() else float(ts[k])


def _cf_from_donor(model, cols, ti, x, c, scale, blocks, max_candidates, margin=0.0):
    """Counterfactual from one donor c: move blocks of features towards c, prune, shrink."""
    cur, chosen, valid = x.copy(), [], False
    ts = np.arange(1, 8) / 8
    cost_of = lambda b: (np.abs(c[blocks[b]] - x[blocks[b]]) / scale[blocks[b]]).sum()
    # (a) forward. If one block can flip the prediction on its own, take the cheapest such move
    #     (tried at 1/8 ... 8/8 of the way to the donor). Otherwise copy the block that raises
    #     the margin of the target class the most, and repeat.
    while not valid:
        cand = [b for b in range(len(blocks)) if b not in chosen and np.any(c[blocks[b]] != cur[blocks[b]])]
        if not cand:
            return None
        A = np.repeat(cur[None, :], len(cand), axis=0)
        for r, b in enumerate(cand):
            A[r, blocks[b]] = c[blocks[b]]
        m = _margin(_proba(model, A, cols), ti)                     # every block copied in full
        full = np.array([cost_of(b) for b in cand])
        if (m > margin).any():
            short = [r for r in np.argsort(full, kind="stable") if m[r] > margin][:max_candidates]
            B = np.repeat(cur[None, :], len(short) * len(ts), axis=0)
            for i, r in enumerate(short):
                idx = blocks[cand[r]]
                B[i * len(ts):(i + 1) * len(ts), idx] = cur[idx][None, :] + ts[:, None] * (c[idx] - cur[idx])[None, :]
            flips = _margin(_proba(model, B, cols), ti).reshape(len(short), len(ts)) > margin
            first = np.where(flips.any(axis=1), flips.argmax(axis=1), len(ts))   # len(ts) = full copy
            cost = np.append(ts, 1.0)[first] * full[short]
            i = int(np.argmin(cost))
            cur = A[short[i]] if first[i] == len(ts) else B[i * len(ts) + first[i]]
            chosen.append(cand[short[i]])
            valid = True
        else:
            r = int(np.lexsort((full, -m))[0])                      # largest margin; ties: cheaper
            cur = A[r]
            chosen.append(cand[r])
    # (b) shrink all changes together: go only as far towards the donor as needed
    t = _first_valid(model, cols, ti, x, cur - x, margin=margin)
    if t is not None:
        cur = x + t * (cur - x)
    # (c) shrink block by block: per round, try every changed block at 0, 1/8, ..., 7/8 of its
    #     current change (0 = put it back) and apply the largest saving that keeps the flip
    fr = np.arange(8) / 8
    for _ in range(3 * len(chosen)):
        if len(chosen) < 2:
            break
        T = np.repeat(cur[None, :], len(chosen) * len(fr), axis=0)
        for i, blk in enumerate(chosen):
            idx = blocks[blk]
            T[i * len(fr):(i + 1) * len(fr), idx] = x[idx][None, :] + fr[:, None] * (cur[idx] - x[idx])[None, :]
        ok = (_margin(_proba(model, T, cols), ti) > margin).reshape(len(chosen), len(fr))
        first = np.where(ok.any(axis=1), ok.argmax(axis=1), len(fr))        # smallest share that still flips
        now = np.array([(np.abs(cur[blocks[blk]] - x[blocks[blk]]) / scale[blocks[blk]]).sum() for blk in chosen])
        saving = (1 - np.append(fr, 1.0)[first]) * now
        i = int(np.argmax(saving))
        if saving[i] <= 0:
            break
        cur = T[i * len(fr) + first[i]]
        if first[i] == 0:
            chosen.pop(i)
    if _margin(_proba(model, cur, cols), ti)[0] <= margin:           # never report an invalid result
        return None
    return cur


def counterfactual(model, x, target, donors, scale, k_donors=3, max_candidates=30, blocks=None,
                   seed=None, donor_frac=1.0, margin=0.0):
    """Smallest change of the window x (in MAD units) that makes the model predict `target`.

    Counterfactual explanation as in Lecture 5 (Wachter et al., 2017): a point close to x that
    the model puts in another class; distance = MAD-L1 = sum over features of |change| / MAD.
    The forest has no gradients, so we search, starting from the nearest unlike neighbours
    (NUN): for each of the `k_donors` nearest donors (real windows the model assigns to
    `target`), move features of x towards the donor (cheapest single-feature flip first),
    then shrink, and keep the closest result. This makes the NUN sparse (few features changed)
    and close. The search is a heuristic: the true minimum can be smaller.

    x                : one window (Series or one-row DataFrame) with the columns of `donors`
    donors           : see donor_pool
    scale            : see mad_scale
    max_candidates   : features that flip the prediction on their own are tried in order of
                       cost; at most this many get the finer step search
    blocks           : {name: [features]} that must change together (default: each feature alone)
    seed, donor_frac : use a random share of the donors (sensitivity check); 1.0 = no randomness
    margin           : required P(target) - largest other probability. 0 = just across the
                       decision boundary (fragile); a larger value gives a more robust flip

    Returns a dict: found, x_cf, changes (feature, from, to, delta, delta_in_mad), distance,
    n_changed, p_before, p_after, donor, nun_distance (MAD-L1 to the nearest donor), reason.
    """
    if isinstance(x, pd.DataFrame):
        if len(x) != 1:
            raise ValueError("x must be one window")
        x = x.iloc[0]
    cols = list(donors.columns)
    _check_names(donors)
    if list(x.index) != cols:
        raise ValueError("x and donors must have the same features in the same order")
    xv = x.to_numpy(dtype=float)
    if not np.isfinite(xv).all():
        raise ValueError("x must be finite (no NaN or inf)")
    classes = list(model.classes_)
    ti = classes.index(target)
    sc = np.asarray(scale.reindex(cols), dtype=float)
    p_before = pd.Series(_proba(model, xv, cols)[0], index=classes)
    out = {"found": False, "x_cf": x.copy(), "distance": np.nan, "n_changed": 0, "p_before": p_before,
           "p_after": p_before, "donor": None, "nun_distance": np.nan, "reason": "",
           "changes": pd.DataFrame(columns=["feature", "from", "to", "delta", "delta_in_mad"])}
    if _margin(p_before.to_numpy()[None, :], ti)[0] > margin:
        out.update(found=True, distance=0.0, reason="already predicted as the target class")
        return out
    D = donors
    if donor_frac < 1.0 and len(D):
        rng = np.random.default_rng(seed)
        D = D.iloc[np.sort(rng.choice(len(D), size=max(1, int(np.ceil(donor_frac * len(D)))), replace=False))]
    if margin > 0 and len(D):                     # a donor must itself clear the required margin
        D = D[_margin(_proba(model, D.to_numpy(dtype=float), cols), ti) > margin]
    if len(D) == 0:
        out["reason"] = "no donor: no reference window is predicted as the target class (with this margin)"
        return out
    Dv = D.to_numpy(dtype=float)
    d_all = (np.abs(Dv - xv[None, :]) / sc[None, :]).sum(axis=1)
    nearest = np.argsort(d_all, kind="stable")[:k_donors]
    out["nun_distance"] = float(d_all[nearest[0]])
    if blocks is None:
        block_idx = [np.array([j]) for j in range(len(cols))]
    else:
        pos = {f: j for j, f in enumerate(cols)}
        block_idx = [np.array([pos[f] for f in feats]) for feats in blocks.values()]
    best = None
    for d in nearest:
        cur = _cf_from_donor(model, cols, ti, xv, Dv[d], sc, block_idx, max_candidates, margin)
        if cur is None:
            continue
        total, n = (np.abs(cur - xv) / sc).sum(), int((cur != xv).sum())
        if best is None or (total, n) < (best[0], best[1]):
            best = (total, n, cur, D.index[d])
    if best is None:
        out["reason"] = "no donor led to a valid counterfactual"
        return out
    total, n, cur, donor = best
    ch = np.flatnonzero(cur != xv)
    changes = pd.DataFrame({"feature": [cols[j] for j in ch], "from": xv[ch], "to": cur[ch],
                            "delta": cur[ch] - xv[ch], "delta_in_mad": (cur[ch] - xv[ch]) / sc[ch]})
    changes = changes.reindex(changes["delta_in_mad"].abs().sort_values(ascending=False).index).reset_index(drop=True)
    out.update(found=True, x_cf=pd.Series(cur, index=cols, name=x.name), changes=changes,
               distance=float(total), n_changed=n, donor=donor,
               p_after=pd.Series(_proba(model, cur, cols)[0], index=classes))
    return out


# ---------------------------------------------------------------- physical plausibility
# Relations that hold for the features of every real window, because of how the features are
# defined (src/features.py), whatever the activity. A feature vector that breaks one of them
# cannot come from any signal. "gravity length" is the only data-derived rule.
RULES = ["min <= mean <= max", "histogram mode inside min..max", "std <= range / 2", "iqr <= range",
         "energy = mean^2 + std^2", "band powers sum to 1", "non-negative", "total = body + gravity",
         "mean magnitude >= magnitude of mean", "gravity length"]
GRAVITY = ["gravity_x__mean", "gravity_y__mean", "gravity_z__mean"]


def _per_signal(F):
    by = {}
    for f in F.columns:
        sig, feat = f.split("__")
        by.setdefault(sig, {})[feat] = F[f].to_numpy(dtype=float)
    return by


def physical_rules_table(F, limits=None, details=False, tol=1e-9):
    """One row per feature vector, one True/False column per rule in RULES.
    With details=True also returns, per rule and row, the signals that break it."""
    limits = limits or {}
    n = len(F)
    ok = {r: np.ones(n, dtype=bool) for r in RULES}
    why = {r: [[] for _ in range(n)] for r in RULES}

    def fail(rule, mask, label):
        ok[rule] &= ~mask
        if details:
            for i in np.flatnonzero(mask):
                why[rule][i].append(label)

    by = _per_signal(F)
    for sig, s in by.items():
        have = set(s)
        if {"min", "mean", "max"} <= have:
            fail("min <= mean <= max", (s["min"] > s["mean"] + tol) | (s["mean"] > s["max"] + tol), sig)
        for mode in ("mode_5", "mode_10"):                                  # catch22 on the raw series:
            if {"min", "max", mode} <= have:                                # the centre of a histogram bin
                fail("histogram mode inside min..max", (s[mode] < s["min"] - tol) | (s[mode] > s["max"] + tol), sig)
        if {"min", "max", "std"} <= have:                                   # Popoviciu's inequality
            fail("std <= range / 2", s["std"] > (s["max"] - s["min"]) / 2 + tol, sig)
        if {"min", "max", "iqr"} <= have:
            fail("iqr <= range", s["iqr"] > s["max"] - s["min"] + tol, sig)
        if {"mean", "std", "energy"} <= have:                               # mean(x^2) = mean^2 + variance
            gap = np.abs(s["energy"] - (s["mean"] ** 2 + s["std"] ** 2))
            fail("energy = mean^2 + std^2", gap > 1e-9 + 1e-7 * np.abs(s["energy"]), sig)
        bands = sorted(k for k in s if k.startswith("bp_"))
        if len(bands) == 5:                                                 # relative band powers
            fail("band powers sum to 1", np.abs(np.sum([s[k] for k in bands], axis=0) - 1) > 1e-7, sig)
        for k in s:
            if k in ("std", "iqr", "energy") or k.startswith("bp_"):
                fail("non-negative", s[k] < -tol, f"{sig}__{k}")
    for ax in "xyz":                                                        # gravity = total_acc - body_acc
        t, b, g = (by.get(f"{p}_{ax}", {}).get("mean") for p in ("total_acc", "body_acc", "gravity"))
        if t is not None and b is not None and g is not None:
            fail("total = body + gravity", np.abs(t - b - g) > 1e-7, f"axis {ax}")
    for sensor in ("body_acc", "body_gyro", "total_acc"):                   # triangle inequality
        means = [by.get(f"{sensor}_{ax}", {}).get("mean") for ax in "xyz"]
        mag = by.get(f"{sensor}_mag", {}).get("mean")
        if mag is not None and all(v is not None for v in means):
            fail("mean magnitude >= magnitude of mean", mag < np.sqrt(np.sum(np.square(means), axis=0)) - 1e-7, sensor)
    if all(g in F.columns for g in GRAVITY):
        lo, hi = limits.get("gravity", (0.9, 1.1))
        length = np.sqrt((F[GRAVITY].to_numpy(dtype=float) ** 2).sum(axis=1))
        fail("gravity length", (length < lo) | (length > hi), "mean gravity vector is not about 1 g long")
    table = pd.DataFrame(ok, index=F.index)
    return (table, why) if details else table


def physical_rules(v, limits=None):
    """The rules for one feature vector (Series): DataFrame [rule, ok, detail]."""
    table, why = physical_rules_table(v.to_frame().T, limits, details=True)
    return pd.DataFrame({"rule": RULES, "ok": [bool(table[r].iloc[0]) for r in RULES],
                         "detail": [", ".join(why[r][0]) for r in RULES]})


def fit_limits(F_train):
    """Data-derived limit: length of the mean gravity vector, 0.5 to 99.5 % of the train windows."""
    length = np.sqrt((F_train[GRAVITY].to_numpy(dtype=float) ** 2).sum(axis=1))
    return {"gravity": tuple(np.percentile(length, [0.5, 99.5]))}


def check_plausibility(x, x_cf, ref_target, limits=None, scale=None):
    """Could a real window have the counterfactual's feature vector? DataFrame [rule, ok, detail].

    1. the physical rules (RULES) on the whole counterfactual;
    2. every changed feature stays inside the 0.5 to 99.5 % range of real windows of the target class;
    3. (if scale is given) it is not further from real target-class windows than x was.
    Passing all rules does not prove that a vector is realistic; failing one proves it is not.
    """
    out = physical_rules(x_cf, limits)
    changed = [f for f in x.index if x[f] != x_cf[f]]
    lo, hi = ref_target[changed].quantile(0.005), ref_target[changed].quantile(0.995)
    outside = [f"{f} = {x_cf[f]:.4g} (range {lo[f]:.4g} to {hi[f]:.4g})" for f in changed
               if not lo[f] <= x_cf[f] <= hi[f]]
    out.loc[len(out)] = ["inside the range of the target class", not outside, "; ".join(outside)]
    if scale is not None:
        R = ref_target.to_numpy(dtype=float)
        sc = np.asarray(scale.reindex(ref_target.columns), dtype=float)
        d0 = (np.abs(R - x.to_numpy(dtype=float)) / sc).sum(axis=1).min()
        d1 = (np.abs(R - x_cf.to_numpy(dtype=float)) / sc).sum(axis=1).min()
        out.loc[len(out)] = ["not further from real target windows", bool(d1 <= d0 * (1 + 1e-9)),
                             f"nearest real window: {d0:.1f} before, {d1:.1f} after (MAD units)"]
    return out


# ---------------------------------------------------------------- counterfactual in the raw signal
TRIADS = tuple(tuple(SIGNALS.index(f"{s}_{ax}") for ax in "xyz") for s in ("body_acc", "body_gyro", "total_acc"))
AXES = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]          # the phone's x, y and z axis
AXES_WIDE = AXES + [(0, 1, 1), (0, 1, -1), (1, 1, 0), (1, -1, 0), (1, 0, 1), (1, 0, -1),
                    (1, 1, 1), (1, 1, -1), (1, -1, 1), (1, -1, -1)]   # plus the diagonals between them


def rotation_matrix(axis, deg):
    """Rotation by `deg` degrees about `axis` (Rodrigues' formula)."""
    a = np.asarray(axis, dtype=float)
    a = a / np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    th = np.deg2rad(deg)
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * (K @ K)


def rotate_windows(X, R):
    """The same recording as a phone mounted rotated by R would see it. X: (..., 9, 128).

    Acceleration and angular velocity are vectors in the phone's frame, so each (x, y, z) triple
    is multiplied by R. Gravity and the magnitudes follow from make_features.
    """
    X = np.asarray(X, dtype=float)
    out = X.copy()
    for tri in TRIADS:
        out[..., list(tri), :] = np.einsum("ij,...jt->...it", R, X[..., list(tri), :])
    return out


def tilt_angle(g1, g2):
    """Angle in degrees between two vectors (e.g. two gravity directions)."""
    g1, g2 = np.asarray(g1, dtype=float), np.asarray(g2, dtype=float)
    c = np.dot(g1, g2) / (np.linalg.norm(g1) * np.linalg.norm(g2))
    return float(np.rad2deg(np.arccos(np.clip(c, -1.0, 1.0))))


def rotation_counterfactual(model, x_raw, target, featurize, axes=AXES, max_deg=20.0, step=0.25, coarse=2.0):
    """Smallest rotation of the phone for which the model predicts `target` for this recording.

    x_raw: one raw window (9, 128). featurize: raw windows (n, 9, 128) -> the model's feature
    table. Every rotated window is a signal that a phone could really record (the same movement,
    the phone mounted differently), so this counterfactual is physically consistent by
    construction. Search per axis and direction: a coarse grid, then `step` before the first flip.

    Returns a dict: found, angle_deg (signed), axis, tilt_deg (change of the gravity direction).
    """
    x_raw = np.asarray(x_raw, dtype=float)
    ti = list(model.classes_).index(target)

    def margins(pairs):
        B = np.stack([rotate_windows(x_raw, rotation_matrix(axes[a], deg)) for a, deg in pairs])
        return _margin(np.asarray(model.predict_proba(featurize(B))), ti)

    grid = np.arange(coarse, max_deg + 1e-9, coarse)
    pairs = [(a, s * g) for a in range(len(axes)) for s in (1, -1) for g in grid]
    ok = margins(pairs) > 0
    out = {"found": False, "angle_deg": np.nan, "axis": None, "tilt_deg": np.nan}
    if not ok.any():
        return out
    fine = []
    for a in range(len(axes)):
        for s in (1, -1):
            hits = [abs(deg) for (aa, deg), o in zip(pairs, ok) if o and aa == a and np.sign(deg) == s]
            if hits:
                fine += [(a, s * v) for v in np.arange(min(hits) - coarse + step, min(hits) + 1e-9, step)]
    ok2 = margins(fine) > 0
    a, deg = min((p for p, o in zip(fine, ok2) if o), key=lambda p: (abs(p[1]), p[0]))
    x_rot = rotate_windows(x_raw, rotation_matrix(axes[a], deg))
    total = list(TRIADS[2])                           # total acceleration: its mean is about gravity
    g0, g1 = x_raw[total].mean(axis=1), x_rot[total].mean(axis=1)
    out.update(found=True, angle_deg=float(deg), axis=tuple(axes[a]), tilt_deg=tilt_angle(g0, g1),
               g_before=g0, g_after=g1)
    return out


# ---------------------------------------------------------------- one confusion, all windows

def analyse_pair(model, F_train, y_train, F_test, y_test, subject_test, true, pred, X_raw=None,
                 featurize=None, max_windows=None, seed=0, k_donors=3, donor_frac=1.0):
    """Counterfactual towards the true class, plausibility and (optionally) the rotation test for
    the test windows of class `true` that the model predicts as `pred`.

    max_windows: analyse a random sample of that many windows (seeded); None = all.
    Rotation search: one of the phone's three axes up to 20 degrees first; if that does not flip
    the prediction, 13 axes up to 45 degrees (rot_wide = True).
    Returns {table (one row per window), cfs, rot, scale, limits, ref_target, errors}.
    """
    y_train = np.asarray(y_train)
    errors = misclassified(model, F_test, y_test, subject_test)
    e = errors[(errors["true"] == true) & (errors["pred"] == pred)].sort_values("row").reset_index(drop=True)
    if max_windows is not None and len(e) > max_windows:
        keep = np.sort(np.random.default_rng(seed).choice(len(e), size=max_windows, replace=False))
        e = e.iloc[keep].reset_index(drop=True)
    scale = mad_scale(F_train[np.isin(y_train, [true, pred])])     # "big" = big among the two classes
    donors = donor_pool(model, F_train, y_train, true)
    ref_target = F_train[y_train == true]
    limits = fit_limits(F_train)
    cfs, rot, rows = {}, {}, []
    for _, r in e.iterrows():
        row = int(r["row"])
        x = F_test.iloc[row]
        cf = counterfactual(model, x, true, donors, scale, k_donors=k_donors, seed=seed, donor_frac=donor_frac)
        cfs[row] = cf
        rec = {"row": row, "subject": int(r["subject"]), "p_pred": r["p_pred"], "p_true": r["p_true"],
               "cf_found": bool(cf["found"]), "n_changed": cf["n_changed"], "distance": cf["distance"],
               "nun_distance": cf["nun_distance"]}
        if cf["found"] and cf["n_changed"]:
            checks = check_plausibility(x, cf["x_cf"], ref_target, limits, scale)
            rec.update(top_feature=cf["changes"]["feature"].iloc[0], top_delta=cf["changes"]["delta"].iloc[0],
                       plausible=bool(checks["ok"].all()),
                       failed_rules="; ".join(checks.loc[~checks["ok"], "rule"]))
        if X_raw is not None and featurize is not None:
            rc = rotation_counterfactual(model, X_raw[row], true, featurize)       # one axis, up to 20 degrees
            wide = not rc["found"]
            if wide:                                                               # 13 axes, up to 45 degrees
                rc = rotation_counterfactual(model, X_raw[row], true, featurize, axes=AXES_WIDE,
                                             max_deg=45.0, coarse=3.0)
            rot[row] = rc
            rec.update(rot_found=rc["found"], rot_angle=rc["angle_deg"], rot_tilt=rc["tilt_deg"], rot_wide=wide)
        rows.append(rec)
    return {"table": pd.DataFrame(rows), "cfs": cfs, "rot": rot, "scale": scale, "limits": limits,
            "ref_target": ref_target, "errors": e}
