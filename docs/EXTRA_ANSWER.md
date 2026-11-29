### Extra (B): Does the model explain itself the same way for every person?

**Answer.** Yes: the model relies on the same signals for all 30 people, including the people it gets wrong
(the same top-3 signal groups for 100% of them; Spearman ρ with the overall ranking
0.94 or higher). What sets the 8 hardest people apart
(27% of the windows, 61% of the errors)
is their data, not the model's reasoning. The 5 with sitting/standing mix-ups mostly sit and stand with
closer phone tilts (median 12° apart vs 22° for the other people), and the posture that goes
wrong usually lies near or past the halfway point between other people's typical sitting and standing tilts, so the
tilt rule the model uses for everyone separates their postures poorly; the 3 with walking mix-ups have walking
measurements far from other people's (up to 5.8 standard deviations).

**Evidence.**
- *Accuracy per person (Fig. E1, Table E1):* cross-validation by person, 5 rounds (GroupKFold on subject,
  each person predicted by a forest that never saw them); accuracy 0.935 over all windows,
  0.780 (subject 14) to 1.000 per
  person. Worst quarter (≤ 0.898): subjects [5, 6, 10, 14, 16, 18, 25, 28]; posture mix-ups [5, 10, 16, 25, 28], walking mix-ups [6, 14, 18].
- *Explanation per person (Fig. E2, E3, Table E3):* grouped SHAP over 16 signal groups; ρ with the overall ranking
  median 0.981 (range 0.941–1.000); ρ vs accuracy
  across people 0.30.
- *Posture mix-ups (Fig. E4, Tables E4–E5):* the smaller a person's sit–stand tilt gap, the more of their sitting and
  standing windows are wrong (Spearman -0.66, 30 people). Compared with the other 29 people's typical tilts,
  the posture that goes wrong more often lies 2.8° (median) closer to its own posture than to the
  other one, vs 15.2° for the other people's postures (0 = halfway; Table E4b); a posture's margin and
  its error rate: Spearman -0.71 (30 people × 2 postures). In their wrong windows the orientation group pushes
  away from the true class (median SHAP on P(true) -0.090, vs
  +0.446 in their correct windows).
- *Walking mix-ups (Fig. E5, Table E6):* subject 14 (WALK->UP): `total_acc_y__bp_0_1hz` shifted +5.8 SD, position 3.19; subject 6 (UP->DOWN): `body_acc_mag__centroid_freq` shifted +2.1 SD, position 0.60; subject 18 (DOWN->UP): `total_acc_mag__embedding_dist` shifted +3.0 SD, position 1.35.
- *Settings:* random forest recipe of `rf_main` ({'max_features': 'sqrt', 'min_samples_leaf': 3}, 500 trees, seed 42) trained 5 times;
  shap 0.49.1 `TreeExplainer` (tree_path_dependent) on 1800 profile windows (10 per
  person and activity, seed 42) plus all 669 wrong windows; hard = accuracy ≤ 25th percentile.

**Check.**
- *The model of Q1–Q3 (Table E7):* `rf_main` on the 9 official test subjects ranks them by accuracy like the
  cross-validation (Spearman 0.95) and gives each person the same explanation profile (median ρ
  0.98). Its SITTING→STANDING errors cluster in subjects [2, 10, 9]
  (82%), as reported in Q2.
- *Another seed:* with forest seed 43 the per-person accuracies correlate at 0.991 and
  7 of the 8 hardest people are the same.

**Caveat.**
- *Model, not people:* this explains these forests on 30 people; it says nothing about why people sit or walk
  differently, and we do not know how each person wore the phone.
- *Sibling forests:* the cross-validation explains 5 forests built with the recipe of `rf_main`, not `rf_main` itself
  (F1 shows they agree on the 9 test subjects).
- *Small groups, not a rule:* 8 hard people, 5 and 3 per kind. The worst-quarter cut is arbitrary (subjects 9 and 2
  lie just above it), and per-person profiles rest on 60 windows each.
- *Tilt is a tendency, not a rule:* subject 25 is posture-hard with a
  normal gap of 21° (explained by the margin: their standing lies near
  the halfway point); subject 16's worse posture still has a margin of 9.4°, and
  subjects [16, 17, 21] have a posture closer
  to the other posture's typical tilt yet under 15 % of its windows wrong. The forest uses more than the average tilt.
- *Correlated features:* as in Q1, read signal groups, not single features.
