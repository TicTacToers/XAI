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
