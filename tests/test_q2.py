"""Tests for src/q2.py, derived from the question and the pass criteria (not from the code).

Q2: "Take windows the model gets wrong. Explain these predictions and find the smallest change in
your features that would change them. Is that change physically plausible, given what the
features measure?"

The first part uses tiny stub models (no cache or data needed). The tests marked with the `har`
fixture use the real data and the main random forest (built and cached on first use).
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import q2  # noqa: E402

try:                                    # property tests need hypothesis (pip install hypothesis)
    from hypothesis import given, settings
    from hypothesis import strategies as st
except ImportError:                     # without it, only the two property tests are skipped
    st = None

    def settings(**kwargs):
        return lambda f: f

    def given(**kwargs):
        def wrap(f):
            @pytest.mark.skip(reason="hypothesis is not installed")
            def skipped():
                pass
            skipped.__name__ = f.__name__
            return skipped
        return wrap


# ----------------------------------------------------------------------------- fixtures
class ThresholdModel:
    """Known black box: class 1 when feature 'a' is above 0.5, else class 0. 'b', 'c' are ignored."""
    classes_ = np.array([0, 1])

    def predict_proba(self, F):
        p1 = np.where(np.asarray(F["a"], dtype=float) > 0.5, 0.9, 0.1)
        return np.column_stack([1 - p1, p1])

    def predict(self, F):
        return self.classes_[self.predict_proba(F).argmax(axis=1)]


class TwoFeatureModel(ThresholdModel):
    """Class 1 only when 'a' > 0.5 AND 'b' > 0: no single feature can flip a window far from both."""

    def predict_proba(self, F):
        hit = (np.asarray(F["a"], dtype=float) > 0.5) & (np.asarray(F["b"], dtype=float) > 0)
        p1 = np.where(hit, 0.9, 0.1)
        return np.column_stack([1 - p1, p1])


@pytest.fixture
def toy():
    rng = np.random.default_rng(1)
    F = pd.DataFrame({"a": rng.uniform(0, 1, 400), "b": rng.normal(0, 1, 400), "c": rng.normal(5, 2, 400)})
    model = ThresholdModel()
    return model, F, model.predict(F)


@pytest.fixture(scope="session")
def har():
    from src.data import load
    from src.features import get_features, make_features
    from src.model import get_models
    X_tr, y_tr, s_tr = load("train")
    X_te, y_te, s_te = load("test")
    F_tr, F_te = get_features("train"), get_features("test")
    rf = get_models()["rf_main"]
    cols = list(F_te.columns)
    return {"X_tr": X_tr, "y_tr": y_tr, "s_tr": s_tr, "X_te": X_te, "y_te": y_te, "s_te": s_te,
            "F_tr": F_tr, "F_te": F_te, "rf": rf, "featurize": lambda X: make_features(X)[cols]}


def _toy_cf(toy, x=None, **kw):
    model, F, y = toy
    x = pd.Series({"a": 0.2, "b": 0.3, "c": 4.0}) if x is None else x
    donors = q2.donor_pool(model, F, y, target=1)
    return q2.counterfactual(model, x, 1, donors, q2.mad_scale(F), **kw), x, model, F


# ----------------------------------------------------------------------------- A. selecting wrong windows
def test_misclassified_is_exactly_the_error_set(toy):
    model, F, y = toy
    y_noisy = y.copy()
    y_noisy[[3, 50, 77]] = 1 - y_noisy[[3, 50, 77]]
    err = q2.misclassified(model, F, y_noisy, subject=np.arange(len(F)))
    assert sorted(err["row"]) == [3, 50, 77] and list(err["subject"]) == list(err["row"])
    assert (err["true"] != err["pred"]).all()
    assert np.allclose(err["p_pred"] + err["p_true"], 1.0)


def test_misclassified_empty_for_a_perfect_model(toy):
    model, F, y = toy
    err = q2.misclassified(model, F, y)
    assert len(err) == 0 and {"row", "true", "pred", "p_true", "p_pred"} <= set(err.columns)


def test_pick_cases_most_confident_typical_closest():
    err = pd.DataFrame({"row": range(5), "true": 4, "pred": 5, "p_true": [.1, .2, .3, .4, .45],
                        "p_pred": [.9, .8, .7, .6, .55], "subject": 1})
    cases = q2.pick_cases(err, true=4, pred=5)
    assert list(cases["case"]) == ["most confident", "typical", "closest call"]
    assert list(cases["row"]) == [0, 2, 4]


def test_pick_cases_with_fewer_than_three_errors():
    err = pd.DataFrame({"row": [7], "true": 4, "pred": 5, "p_true": [.4], "p_pred": [.6], "subject": 1})
    assert list(q2.pick_cases(err, 4, 5)["row"]) == [7]
    assert len(q2.pick_cases(err, 1, 2)) == 0


# ----------------------------------------------------------------------------- B. counterfactual
def test_cf_flips_and_finds_the_known_optimum(toy):
    cf, x, model, F = _toy_cf(toy)
    assert cf["found"]
    assert model.predict(cf["x_cf"].to_frame().T)[0] == 1                       # valid
    assert 0.5 < cf["x_cf"]["a"] <= 0.5 + 0.01                                  # just across the threshold
    assert cf["n_changed"] == 1 and list(cf["changes"]["feature"]) == ["a"]     # sparse


def test_cf_never_touches_irrelevant_features(toy):
    cf, x, *_ = _toy_cf(toy)
    assert cf["x_cf"]["b"] == x["b"] and cf["x_cf"]["c"] == x["c"]


def test_cf_needs_two_features_when_no_single_one_can_flip():
    rng = np.random.default_rng(2)
    F = pd.DataFrame({"a": rng.uniform(0, 1, 500), "b": rng.normal(0, 1, 500), "c": rng.normal(5, 2, 500)})
    model = TwoFeatureModel()
    donors = q2.donor_pool(model, F, model.predict(F), 1)
    x = pd.Series({"a": 0.1, "b": -1.0, "c": 5.0})
    cf = q2.counterfactual(model, x, 1, donors, q2.mad_scale(F), k_donors=5)
    assert cf["found"] and model.predict(cf["x_cf"].to_frame().T)[0] == 1
    assert set(cf["changes"]["feature"]) == {"a", "b"} and cf["x_cf"]["c"] == 5.0
    assert 0.5 < cf["x_cf"]["a"] <= 0.5 + 0.08 and 0 < cf["x_cf"]["b"] <= 0.3   # both shrunk to near the edge


def test_cf_distance_is_sum_of_scaled_changes(toy):
    cf, x, model, F = _toy_cf(toy)
    by_hand = (np.abs(cf["x_cf"] - x) / q2.mad_scale(F)).sum()
    assert np.isclose(cf["distance"], by_hand)
    assert np.isclose(cf["changes"]["delta_in_mad"].abs().sum(), by_hand)


def test_cf_for_an_already_correct_window_is_no_change(toy):
    cf, x, *_ = _toy_cf(toy, x=pd.Series({"a": 0.8, "b": 0.0, "c": 5.0}))
    assert cf["found"] and cf["n_changed"] == 0 and cf["distance"] == 0.0


def test_cf_without_donors_reports_not_found(toy):
    model, F, y = toy
    cf = q2.counterfactual(model, pd.Series({"a": 0.2, "b": 0.3, "c": 4.0}), 1, F.iloc[0:0], q2.mad_scale(F))
    assert cf["found"] is False and "donor" in cf["reason"]


def test_cf_same_seed_same_result_other_seed_still_valid(toy):
    a, x, model, F = _toy_cf(toy, seed=3, donor_frac=0.5)
    b, *_ = _toy_cf(toy, seed=3, donor_frac=0.5)
    c, *_ = _toy_cf(toy, seed=4, donor_frac=0.5)
    assert a["x_cf"].equals(b["x_cf"]) and a["donor"] == b["donor"]
    assert c["found"] and model.predict(c["x_cf"].to_frame().T)[0] == 1


def test_cf_margin_gives_a_more_robust_flip_and_nun_distance_bounds_it(toy):
    class Smooth(ThresholdModel):          # P(class 1) rises linearly with 'a'
        def predict_proba(self, F):
            p1 = np.clip(np.asarray(F["a"], dtype=float), 0, 1)
            return np.column_stack([1 - p1, p1])
    _, F, _ = toy
    model = Smooth()
    donors = q2.donor_pool(model, F, model.predict(F), 1)
    x = pd.Series({"a": 0.2, "b": 0.3, "c": 4.0})
    fragile = q2.counterfactual(model, x, 1, donors, q2.mad_scale(F))
    robust = q2.counterfactual(model, x, 1, donors, q2.mad_scale(F), margin=0.4)
    assert 0.5 < fragile["x_cf"]["a"] <= 0.52                      # P = 0.5 is the boundary
    assert 0.7 < robust["x_cf"]["a"] <= 0.72                       # margin 0.4 -> P(class 1) > 0.7
    assert robust["distance"] > fragile["distance"]
    assert fragile["distance"] <= fragile["nun_distance"]          # never worse than the whole neighbour


def test_cf_blocks_move_together(toy):
    cf, x, model, F = _toy_cf(toy, blocks={"ab": ["a", "b"], "c": ["c"]})
    assert cf["found"] and model.predict(cf["x_cf"].to_frame().T)[0] == 1
    assert set(cf["changes"]["feature"]) <= {"a", "b"} and "a" in set(cf["changes"]["feature"])


def test_mad_scale_handles_constant_and_zero_mad_features():
    F = pd.DataFrame({"const": np.ones(50), "mostly_zero": [0.0] * 45 + [1.0] * 5, "normal": np.arange(50.0)})
    s = q2.mad_scale(F)
    assert np.isfinite(s).all() and (s > 0).all()
    assert s["const"] == 1.0                                               # nothing to scale by
    assert np.isclose(s["mostly_zero"], 0.1)       # MAD is 0 -> mean absolute deviation (Lecture 5): 5 / 50
    assert np.isclose(s["normal"], 12.5)           # median |x - 24.5| of 0..49


@settings(max_examples=30, deadline=None)
@given(**({} if st is None else dict(threshold=st.floats(0.15, 0.85), start=st.floats(0.0, 0.1),
                                    seed=st.integers(0, 10_000))))
def test_cf_property_valid_and_minimal_on_random_threshold_models(threshold, start, seed):
    class M(ThresholdModel):
        def predict_proba(self, F):
            p1 = np.where(np.asarray(F["a"], dtype=float) > threshold, 0.9, 0.1)
            return np.column_stack([1 - p1, p1])
    rng = np.random.default_rng(seed)
    F = pd.DataFrame({"a": rng.uniform(0, 1, 200), "b": rng.normal(0, 1, 200), "c": rng.normal(5, 2, 200)})
    model = M()
    donors = q2.donor_pool(model, F, model.predict(F), 1)
    cf = q2.counterfactual(model, pd.Series({"a": start, "b": 0.0, "c": 5.0}), 1, donors, q2.mad_scale(F))
    assert cf["found"] and cf["x_cf"]["a"] > threshold
    assert cf["x_cf"]["a"] - threshold <= 0.02 and cf["n_changed"] == 1


# ----------------------------------------------------------------------------- C. hostile input
def test_cf_rejects_nan_and_inf(toy):
    model, F, y = toy
    donors, scale = q2.donor_pool(model, F, y, 1), q2.mad_scale(F)
    for bad in (np.nan, np.inf):
        with pytest.raises(ValueError, match="finite"):
            q2.counterfactual(model, pd.Series({"a": bad, "b": 0.3, "c": 4.0}), 1, donors, scale)


def test_duplicate_feature_names_are_rejected(toy):
    model, F, y = toy
    dup = pd.concat([F, F[["a"]]], axis=1)
    with pytest.raises(ValueError, match="duplicate"):
        q2.mad_scale(dup)
    with pytest.raises(ValueError, match="duplicate"):
        q2.misclassified(model, dup, y)


def test_cf_rejects_wrong_column_order(toy):
    model, F, y = toy
    donors, scale = q2.donor_pool(model, F, y, 1), q2.mad_scale(F)
    with pytest.raises(ValueError, match="same features"):
        q2.counterfactual(model, pd.Series({"b": 0.3, "a": 0.2, "c": 4.0}), 1, donors, scale)


def test_cf_accepts_series_and_one_row_frame(toy):
    model, F, y = toy
    donors, scale = q2.donor_pool(model, F, y, 1), q2.mad_scale(F)
    x = pd.Series({"a": 0.2, "b": 0.3, "c": 4.0})
    a = q2.counterfactual(model, x, 1, donors, scale)
    b = q2.counterfactual(model, x.to_frame().T, 1, donors, scale)
    assert a["x_cf"].equals(b["x_cf"])


# ----------------------------------------------------------------------------- D. physical plausibility rules
def _failed(v, limits=None):
    r = q2.physical_rules(v, limits)
    return set(r.loc[~r["ok"], "rule"])


def test_rules_flag_impossible_vectors(har):
    limits = q2.fit_limits(har["F_tr"])
    real = har["F_tr"].iloc[0]
    assert _failed(real, limits) <= {"gravity length"}             # a real window breaks no definition
    v = real.copy(); v["total_acc_y__mean"] = v["total_acc_y__max"] + 0.05
    assert {"min <= mean <= max", "energy = mean^2 + std^2", "total = body + gravity"} <= _failed(v, limits)
    v = real.copy(); v["total_acc_y__mode_5"] = v["total_acc_y__max"] + 0.05
    assert _failed(v, limits) - {"gravity length"} == {"histogram mode inside min..max"}
    v = real.copy(); v["body_acc_x__std"] = (v["body_acc_x__max"] - v["body_acc_x__min"]) * 0.8
    assert "std <= range / 2" in _failed(v, limits)
    v = real.copy(); v["body_gyro_z__iqr"] = (v["body_gyro_z__max"] - v["body_gyro_z__min"]) * 1.5
    assert "iqr <= range" in _failed(v, limits)
    v = real.copy(); v["body_gyro_z__bp_1_3hz"] += 0.2
    assert "band powers sum to 1" in _failed(v, limits)
    v = real.copy(); v["gravity_x__mean"] = 0.5 * v["gravity_x__mean"]
    assert "gravity length" in _failed(v, limits)
    v = real.copy(); v["body_acc_y__std"] = -0.1
    assert "non-negative" in _failed(v, limits)
    v = real.copy(); v["total_acc_mag__mean"] = 0.5               # shorter than the vector of the axis means
    assert "mean magnitude >= magnitude of mean" in _failed(v, limits)


def test_every_real_window_passes_the_rules_that_follow_from_the_definitions(har):
    """Volume: 10,299 real windows. A rule that fails on real data would be a wrong rule."""
    F = pd.concat([har["F_tr"], har["F_te"]], ignore_index=True)
    table = q2.physical_rules_table(F)
    assert len(table) == 10_299
    assert table[[r for r in q2.RULES if r != "gravity length"]].all().all()
    with_limits = q2.physical_rules_table(F, q2.fit_limits(har["F_tr"]))
    assert with_limits["gravity length"].mean() > 0.98           # data-derived: 0.5 to 99.5 % of train


def test_range_check_looks_only_at_changed_features(har):
    ref = har["F_tr"][har["y_tr"] == 4]
    x = ref.iloc[0].copy()
    x_cf = x.copy(); x_cf["total_acc_y__mean"] = 5.0             # absurd: 5 g on a resting axis
    row = q2.check_plausibility(x, x_cf, ref).set_index("rule").loc["inside the range of the target class"]
    assert not row["ok"] and "total_acc_y__mean" in row["detail"]
    assert q2.check_plausibility(x, x.copy(), ref)["ok"].all()


# ----------------------------------------------------------------------------- E. rotation of the raw window
def test_rotation_identity_at_0_and_360(har):
    X = har["X_te"][:5]
    for deg in (0.0, 360.0):
        assert np.allclose(q2.rotate_windows(X, q2.rotation_matrix([0, 0, 1], deg)), X, atol=1e-12)


@settings(max_examples=25, deadline=None)
@given(**({} if st is None else dict(
    ax=st.tuples(st.floats(-1, 1), st.floats(-1, 1), st.floats(-1, 1)).filter(lambda a: sum(v * v for v in a) > 1e-3),
    deg=st.floats(-180, 180), i=st.integers(0, 2946))))
def test_rotation_keeps_every_vector_length(har, ax, deg, i):
    """Rotating the phone cannot change how strongly it is accelerated or turned at any instant."""
    X = har["X_te"][i:i + 1]
    Xr = q2.rotate_windows(X, q2.rotation_matrix(ax, deg))
    for tri in q2.TRIADS:
        before = np.sqrt((X[0, list(tri), :] ** 2).sum(axis=0))
        after = np.sqrt((Xr[0, list(tri), :] ** 2).sum(axis=0))
        assert np.allclose(before, after, atol=1e-10)


def test_rotation_moves_gravity_by_exactly_the_angle():
    X = np.zeros((1, 9, 128))
    X[0, q2.TRIADS[2][0], :] = 1.0                                # gravity along +x: phone upright
    Xr = q2.rotate_windows(X, q2.rotation_matrix([0, 0, 1], 10.0))
    g0, g1 = X[0, list(q2.TRIADS[2])].mean(axis=1), Xr[0, list(q2.TRIADS[2])].mean(axis=1)
    assert np.isclose(q2.tilt_angle(g0, g1), 10.0) and np.isclose(np.linalg.norm(g1), 1.0)


def test_tilt_angle_known_vectors():
    assert np.isclose(q2.tilt_angle([1, 0, 0], [0, 1, 0]), 90.0)
    assert np.isclose(q2.tilt_angle([1, 0, 0], [2, 0, 0]), 0.0)
    assert np.isclose(q2.tilt_angle([1, 0, 0], [np.cos(np.deg2rad(10)), np.sin(np.deg2rad(10)), 0]), 10.0)


def test_rotation_cf_returns_the_smallest_flipping_angle():
    class TiltModel:                      # "SITTING" (4) once gravity on y exceeds 0.1 g, else "STANDING" (5)
        classes_ = np.array([4, 5])

        def predict_proba(self, F):
            p4 = np.where(np.asarray(F["total_acc_y__mean"]) > 0.1, 0.8, 0.2)
            return np.column_stack([p4, 1 - p4])

    def featurize(X):                     # only the feature the stub model reads
        return pd.DataFrame({"total_acc_y__mean": X[:, q2.TRIADS[2][1], :].mean(axis=1)})
    X = np.zeros((9, 128))
    X[q2.TRIADS[2][0], :] = 1.0
    out = q2.rotation_counterfactual(TiltModel(), X, 4, featurize, step=0.25)
    expected = np.rad2deg(np.arcsin(0.1))                         # 5.74 degrees about the z axis
    assert out["found"] and out["axis"] == (0, 0, 1)
    assert expected < abs(out["angle_deg"]) <= expected + 0.25 + 1e-9
    assert np.isclose(out["tilt_deg"], abs(out["angle_deg"]))
    assert q2.rotation_counterfactual(TiltModel(), X, 4, featurize, max_deg=4)["found"] is False


def test_rotated_window_gives_features_that_pass_all_rules(har):
    """A rotated recording is still a real signal, so its features must obey every definition."""
    X = q2.rotate_windows(har["X_te"][100:110], q2.rotation_matrix([0, 0, 1], 7.0))
    table = q2.physical_rules_table(har["featurize"](X))
    assert table[[r for r in q2.RULES if r != "gravity length"]].all().all()


# ----------------------------------------------------------------------------- F. integration on the real data
def test_q2_pipeline_valid_reproducible_and_fast(har):
    rf = har["rf"]
    n_jobs = rf.n_jobs
    rf.set_params(n_jobs=1)

    def run():
        t0 = time.time()
        res = q2.analyse_pair(rf, har["F_tr"], har["y_tr"], har["F_te"], har["y_te"], har["s_te"], true=4, pred=5,
                              X_raw=har["X_te"], featurize=har["featurize"], max_windows=12, seed=0, k_donors=2)
        return res, time.time() - t0
    try:
        a, seconds = run()
        b, _ = run()
    finally:
        rf.set_params(n_jobs=n_jobs)
    table = a["table"]
    assert len(table) == 12 and table["cf_found"].all()
    for row, cf in a["cfs"].items():                              # every reported counterfactual is valid
        assert rf.predict(cf["x_cf"].to_frame().T)[0] == 4
        assert cf["n_changed"] >= 1 and cf["distance"] > 0
        assert har["y_te"][row] == 4 and rf.predict(har["F_te"].iloc[[row]])[0] == 5
    for row, rc in a["rot"].items():                              # every reported rotation really flips
        if rc["found"]:
            Xr = q2.rotate_windows(har["X_te"][row], q2.rotation_matrix(rc["axis"], rc["angle_deg"]))
            assert rf.predict(har["featurize"](Xr[None]))[0] == 4
    pd.testing.assert_frame_equal(a["table"], b["table"])         # same numbers on a second run
    assert seconds < 60                                           # 12 windows; budget: about 1 s per window
