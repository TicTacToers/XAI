### Extra (B): Does the model reason differently for the people it gets wrong, or is their data different?

**Answer.** No, the model relies on almost the same signals for all 30 people (Spearman ρ ≥
0.94 between each person's ranking of signal groups and the overall ranking). The
8 hardest people (27% of the windows,
61% of the errors) differ in their data: the 5 with
sitting/standing mix-ups sit and stand with closer phone tilts (median 12° apart vs 22° for the
other people), and the 3 with walking mix-ups have walking measurements far from everyone else's (up to
5.8 standard deviations).

**Evidence.**
- *Accuracy per person (Tables E1–E2):* cross-validation by person, 5 rounds (GroupKFold on subject, each
  person predicted by a forest that never saw them); accuracy 0.935 over all windows,
  0.780 (subject 14) to 1.000 per
  person. Worst quarter (≤ 0.898): subjects [5, 6, 10, 14, 16, 18, 25, 28]; posture mix-ups [5, 10, 16, 25, 28], walking mix-ups [6, 14, 18].
- *Explanation per person (Fig. E1, Table E3):* grouped SHAP over 16 signal groups; ρ with the overall ranking
  median 0.981 (range 0.941–1.000); ρ vs accuracy
  across people 0.30, so the hard people do not get different explanations.
- *Posture mix-ups (Fig. E2, Tables E4–E4b):* the smaller a person's sit–stand tilt gap, the more of their sitting and
  standing windows are wrong (Spearman -0.66, 30 people). Compared with the other 29 people's typical tilts,
  the posture that goes wrong more often has a median margin of 2.8° for the posture-hard people
  vs 15.2° for the other people's postures (0 = halfway); a posture's margin and its error rate: Spearman
  -0.71 (30 people × 2 postures).
- *Walking mix-ups (Fig. E3, Table E5):* subject 14 (WALK->UP): `total_acc_y__bp_0_1hz` shifted +5.8 SD; subject 6 (UP->DOWN): `body_acc_mag__centroid_freq` shifted +2.1 SD; subject 18 (DOWN->UP): `total_acc_mag__embedding_dist` shifted +3.0 SD.
- *Settings:* random forest recipe of `rf_main` ({'max_features': 'sqrt', 'min_samples_leaf': 3}, 500 trees, seed 42) trained 5 times;
  shap 0.49.1 `TreeExplainer` (tree_path_dependent) on 1800 profile windows (10 per
  person and activity, seed 42) plus the 164 wrong windows of the walking-hard people; hard =
  accuracy ≤ 25th percentile.

**Check.** `rf_main` (the model of Q1–Q3) on the 9 official test subjects (Table E6) ranks them by accuracy like the
cross-validation (Spearman 0.95) and gives each person the same explanation profile (median ρ
0.98).

**Caveat.**
- *Model, not people:* this explains these forests on 30 people; it says nothing about why people sit or walk
  differently, and we do not know how each person wore the phone.
- *Sibling forests:* the cross-validation explains 5 forests built with the recipe of `rf_main`, not `rf_main` itself
  (the check shows they agree on the 9 test subjects).
- *Small groups:* 8 hard people, 5 and 3 per kind; the worst-quarter cut is arbitrary.
- *Tilt is a tendency, not a rule:* subject 25 is posture-hard with a normal gap of 21°, and
  subject 17 (sit -6.0°, 11% wrong) and subject 21 (sit -2.3°, 0% wrong) have a posture with a negative margin but few errors.
- *Correlated features:* as in Q1, read signal groups, not single features.
