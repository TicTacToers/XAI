# Design decisions

The choices we made and why. The code interface is in [FOUNDATION.md](FOUNDATION.md).

## Data

**D1. Split.** We use the official split by subject: 21 train and 9 test subjects, no overlap. All
tuning and cross-validation use GroupKFold(5) on subject. The test set is never used for tuning.

**D2. Signals.** The 9 raw signals are read in sorted file order: `body_acc_x/y/z`,
`body_gyro_x/y/z`, `total_acc_x/y/z`.

## Features

**D3. 15 signals.** The 9 raw signals, plus `gravity_x/y/z = total_acc − body_acc` and the
magnitudes (Euclidean norm over x, y, z) of `body_acc`, `body_gyro` and `total_acc`.

**D4. 33 features per signal.**
- 22 catch22 features (aeon, default settings). aeon computes them on the raw series, so some of
  them also reflect the signal level: `mode_5` and `mode_10` correlate strongly with the mean (0.991
  for `total_acc_y`).
- 6 statistics: mean, std, min, max, iqr, energy (= mean of x²).
- 5 relative band powers (Welch, 50 Hz, one 128-sample window): 0–1, 1–3, 3–8, 8–15, 15–25 Hz. They
  sum to 1 per signal, so they are collinear.

**D5. Dropped columns.** Columns that are constant or contain NaN on the train set are dropped from
both sets. That removes 6 constant gravity columns and leaves 489 features. To compute features for
new windows, use `make_features(X)[get_features("train").columns]`.

## Provided 561 features

**D6. Duplicate names and scaling.** The 561 names contain only 477 distinct ones (42 names appear
three times). Repeats get `__dup1`, `__dup2` in file order. The values are scaled to [−1, 1], so only our
own features can be read in physical units.

**D7. Groups.** Each feature gets a family (`tBodyAcc`, `tGravityAcc`, `tBodyAccJerk`, `tBodyGyro`,
`tBodyGyroJerk`, `*Mag`, `fBody*`, `angle`) and a domain (time, frequency, angle). `*Mag` covers
magnitudes in both domains.

## Models

**D8. Random forest.** 500 trees, seed 42. We tuned `max_features` and `min_samples_leaf` with
GroupKFold(5) on subject, using 100-tree forests to save time; the result is `max_features="sqrt"`,
`min_samples_leaf=3`. The four settings scored within 0.004 of each other.

**D9. RF on the 561 provided features.** Same settings as the main RF, not tuned separately, so the
comparison is about the features only.

**D10. Baselines.** Most-frequent class, and logistic regression on standardised features
(default C = 1, not tuned).

## Reproducibility

**D11. Seeds.** `SEED = 42` for every model and every random sample; 43 is used only for the
robustness checks.

**D12. Caching.** Slow steps are cached in `cache/` and rebuilt automatically when missing. The cache
does not notice code changes: **delete `cache/` after changing feature or model code.**

**D13. Colab.** The notebooks install only aeon and shap, both with `--no-deps`, and use Colab's
preinstalled versions of everything else. Reinstalling numpy would force a runtime restart. `requirements.txt` lists the
versions we tested locally; the notebooks print the versions they actually use.

## Q1: which features separate the activities, and why are some confused?

**D14. Methods.** Only methods from the course: SHAP, ALE, a decision tree as a surrogate, and the
H-statistic. The shared team function `grouped_importance` computes grouped SHAP importance.

**D15. Signal groups.** SHAP values are summed per signal (15 groups), plus an extra `orientation`
group: all gravity and total_acc x/y/z columns. They carry the same orientation information, so on
their own each looks less important than it is.

**D16. SHAP.** TreeExplainer on the RF's class probabilities, on a stratified sample of 300 test
windows. For the confused pairs we use all test windows of the two classes.

**D17. Confused pairs.** The three class pairs with the most test errors, counting both directions.

**D18. ALE instead of PDP.** The features are strongly correlated, and ALE handles that better.
20 bins, all test windows.

**D19. Surrogate tree.** A decision tree trained to copy the RF's predictions. Depth 4 is the
smallest depth with a leaf for every class; it agrees with the RF on 89 % of test windows.

**D20. H-statistic.** Measured for 5 features per confused pair on 300 windows. Strongly correlated
features (|r| ≥ 0.8) are skipped, because the method assumes features can be varied independently.

**D21. Checks.** The SHAP ranking is recomputed with a different sample and with an RF trained with
another seed. The top features of each confused pair are also recomputed with that RF, on the same windows. As a second method, we compare the features the surrogate tree uses with the SHAP
ranking.

## Q2: why are windows misclassified, what is the smallest change that corrects them, is it plausible?

**D22. Which windows.** All test windows of the most frequent confusion, counted by direction
(true → predicted). Three windows are shown in detail and are picked by rule, not by eye: the most
confident mistake, the median and the closest call of P(predicted) − P(true). The next three
confusions get a seeded sample of 15 windows each to limit the run time.

**D23. Local explanation.** TreeSHAP as in D16, on all wrong windows of the confusion, read per
signal group (D15). Single features are near-copies of each other (mean, histogram modes, min and
max of `total_acc_y` and `gravity_y`), so single-feature SHAP values are small and unstable.

**D24. Distance.** MAD-L1 as in Lecture 5 (Wachter et al., 2017): sum over features of
|change| / MAD. The MAD is taken over the train windows of the two classes of the confusion, not
over all six: the walking windows would inflate the MAD of the movement features, and a change that
is large for a resting window would then look almost free. A feature with MAD = 0 gets its mean
absolute deviation, as in the lecture.

**D25. Counterfactual search.** A random forest has no gradients, so Wachter's loss cannot be
minimised by gradient descent. We start from the nearest unlike neighbours (real train windows of
the true class that the forest also assigns to it), move features of the wrong window towards the
neighbour (the cheapest single-feature flip if one exists, otherwise the feature that raises the
margin of the true class the most), then shrink the changes as far as the prediction stays flipped.
The target is the true class; a counterfactual is valid when the true class has the largest
probability (margin 0, so it lies just across the decision boundary). The search is deterministic
and every result is checked with the model. It is a heuristic: the true minimum can be smaller.

**D26. Two neighbours per window.** `K_DONORS = 2`. On 20 windows, three neighbours gave the same
median distance at 1.7 times the run time.

**D27. Plausibility rules.** Nine relations that follow from the feature definitions
(`src/q2.py`, `RULES`), for example min ≤ mean ≤ max, energy = mean² + std² and
total_acc = body_acc + gravity. All 10,299 real windows pass them (`tests/test_q2.py`), so a
counterfactual that breaks one cannot come from any signal. Three data-based checks are reported
separately: the length of the mean gravity vector, the 0.5 to 99.5 % range of the true class, and
the distance to the nearest real window. Passing all of them does not prove that a vector is
realistic, and the catch22 features other than the histogram modes have no rule.

**D28. Second counterfactual in the raw signal.** We rotate the 9 raw signals as if the phone were
mounted at a different angle and recompute all 489 features. A rotated recording is a real signal,
so it passes D27 by construction, and it is something a person can actually do, unlike setting one
feature. Search: the phone's three axes, both directions, up to 20° (2° grid, then 0.25° steps); if
nothing flips, 13 axes up to 45°. This is the second method for Q2; counterfactuals across seeds
and LIME vs SHAP on the same windows follow in the Q2 check.

**D29. What counts as a small tilt.** Angles between gravity directions (mean gravity vector of a
window): within one subject and activity, between the two activities within a subject, and between
subjects. Train subjects only.

**D30. Run time and caching.** Q2 makes many small predict calls, so the forest runs with
`n_jobs=1` during the notebook (about 4 times faster for these calls) and is reset at the end.
Results are cached as `cache/q2_*.joblib` (D12 applies).

**D31. Answer text.** The last code cell builds the four-part answer from the computed numbers and
writes it to `docs/Q2_ANSWER.md`, so text and code cannot drift apart.

## Q3: do our features and the 561 provided features rely on the same information?

**D32. Models.** `rf_main` (our 489 features) vs `rf_provided` (561 features), the same random forest (D9), on the
same test windows. Differences come from the features only.

**D33. Common groups.** The two feature sets share no names, so both are mapped to 3 physical groups by source
signal: orientation (ours: `gravity_*`, `total_acc_x/y/z`, as in D15; 561: `tGravityAcc*`, `tGravityAccMag*`,
`angle(…)`), movement (ours: `body_acc_*`, `body_acc_mag`, `total_acc_mag`; 561: all other accelerometer
features) and rotation (everything from the gyroscope). `total_acc_mag` goes to movement because a magnitude does
not depend on orientation.

**D34. Main method.** The team's `grouped_importance` (grouped SHAP, D14) on the same 300 stratified test
windows as Q1. Both models output probabilities for the same classes, so their SHAP values are on the same scale;
we also report each group's share of the model's total.

**D35. Checks.** (1) Grouped permutation importance: all columns of a group shuffled with one shared permutation,
all test windows, 10 shuffles, drop in accuracy and per-class recall. (2) Both forests retrained with seed 43 and a
new SHAP sample. (3) Our `total_acc_x/y/z` and `total_acc_mag` as separate groups. (4) Drop-group-and-retrain and
only-group, with 100-tree forests as in the tuning (D8), to save time.

**D36. Redundancy demo.** Four near-identical x-tilt features per feature set, shuffled one at a time vs together,
show why single-feature importances can't be compared between the sets.

## Q2 check: are the counterfactuals stable, and does LIME agree with SHAP?

**D37. Sample.** A1, A2 and B use 30 of the wrong windows: the three Q2 cases (D22) plus 27 drawn with seed 42,
because LIME and the counterfactual searches make many small predict calls. A3 tests all Q2 counterfactuals.

**D38. Counterfactuals across seeds (A1).** `q2.counterfactual` with a random half of the donors (`donor_frac=0.5`),
seeds 1 to 3, otherwise as in D25 and D26. Compared with the Q2 counterfactual by distance, number of changed
features, mechanism (the largest change is a level feature of `total_acc_y` or `gravity_y`) and the Jaccard overlap of
the changed features and signals.

**D39. Robust flip (A2).** `margin=0.2`: the true class must beat every other class by 0.2 instead of 0 (D25), so the
counterfactual does not sit exactly on the decision boundary.

**D40. Transfer to another forest (A3).** A forest with the same settings and seed 43 (D11). We count how many
counterfactuals of the seed-42 forest also make it predict the true class.

**D41. LIME (B).** lime 0.2.0.1 `LimeTabularExplainer` with its defaults (quartile discretisation, 5,000
perturbations, kernel width 0.75 · √489), all 489 features, target P(STANDING), seeds 1 and 2; installed with
`--no-deps` like shap (D13). Compared per window with the Q2 TreeSHAP values: top-10 features, Spearman ρ over the
15 signals (D15) and the direction of the orientation group. LIME against LIME with the other seed gives LIME's own
noise level.

