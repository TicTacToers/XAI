### Q2: Why are windows misclassified, what is the smallest change that corrects them, and is it plausible?

**Answer.** The model calls 94 SITTING windows STANDING because in these windows the phone is oriented the way it
usually is when people stand: the orientation features add +0.30 to P(STANDING), and 77 of the
94 windows come from 3 of the 9 test subjects. The smallest change we found that corrects a prediction alters a median
of 3 of the 489 features, most of them the gravity level on the phone's y axis
(238 of 297 changed features), by a median of +0.10 g. As an edit of single features this is
physically impossible in 87 of 94 cases (for example the mean leaves the min to max range of its own signal),
but done physically, as a tilt of the phone, it is possible: a rotation of 3.1° in the median
(below 5° for three quarters of the windows, at most 30.5°) corrects 94 of 94
predictions, which is small next to the 12° by which one person's SITTING windows vary.

**Evidence.**
- *Explanation (Fig. Q2.2a, Tables Q2.2 and Q2.3):* TreeSHAP on P(STANDING) for all 94 wrong windows; base value
  0.19, mean prediction 0.66. The `orientation` group (gravity and total_acc axes)
  contributes +0.30 on average; the top single features are `total_acc_y__mode_5`, `gravity_y__min` and `gravity_y__mode_5`.
- *Smallest change (Fig. Q2.2b, Table Q2.4):* counterfactuals towards the true class, found for 94 of 94
  windows and verified with the model; median MAD-L1 distance 2.04 (quartiles 0.89 to 4.15),
  3 features changed (quartiles 2 to 4); the whole nearest unlike neighbour is
  692 MAD away and differs in all 489 features. In 78 of 94 windows the largest
  change is a level feature (mean, histogram mode, min or max) of `total_acc_y` or `gravity_y`.
- *Plausibility (Table Q2.5):* 87 of 94 counterfactuals break at least one rule that every real signal obeys;
  6 pass every check. Most often broken:
  `histogram mode inside min..max` (68), `min <= mean <= max` (59), `energy = mean^2 + std^2` (54).
- *Settings:* SHAP: shap 0.49.1 `TreeExplainer`, tree_path_dependent (reference = the training data stored in
  the trees), class probabilities of the 500-tree random forest (seed 42, test accuracy 0.9240).
  Counterfactuals: MAD-L1 distance (sum of |change| / MAD, MAD over the train windows of SITTING and STANDING); search from
  the 2 nearest unlike neighbours (real train windows that the model assigns to SITTING): cheapest single-feature
  flip first, otherwise greedy copy, then shrink; valid = SITTING has the largest probability (margin 0); no randomness. Plausibility: 9 rules that follow from the feature definitions
  plus 3 data-based checks (length of the gravity vector, 0.5 to 99.5 % range of the SITTING train windows,
  distance to the nearest real SITTING window).

**Check.**
- *Second method, in the raw signal (Fig. Q2.2c, Q2.2d):* rotating the 9 recorded signals as if the phone were mounted
  differently, recomputing the 489 features and predicting again corrects 94 of 94 windows (79 about a
  single phone axis within 20°), with a median rotation of 3.1° (quartiles 1.6° to
  4.9°), mostly about axis (0, 0, 1) (76 of 94). Both methods point
  to the same mechanism: these rotations shift gravity on the y axis by +0.05 g (median) while moving
  all features together; the feature counterfactual shifts the few features it edits by +0.10 g, a tilt of about 5.5°.
- *Is a tilt that small plausible (Table Q2.6)?* Among the 21 train subjects, one subject's SITTING windows lie
  12° from that subject's own mean direction, SITTING and STANDING differ by 22° within a subject and
  subjects differ by 10° from each other (medians).
- *Other confusions (Table Q2.7):* STANDING → SITTING: median 4 features, 15 of 15 corrected by rotation; WALKING_DOWNSTAIRS → WALKING: median 2 features, 10 of 15 corrected by rotation; WALKING_DOWNSTAIRS → WALKING_UPSTAIRS: median 5 features, 15 of 15 corrected by rotation.

**Caveat.**
- *Model, not people:* a counterfactual says what would change the prediction of this forest. It does not say that
  tilting a phone makes a person sit, and it says nothing about causes.
- *Not unique, not exact, fragile:* many counterfactuals exist and our search is a heuristic, so the true smallest
  change can be smaller. Rotations were searched about fixed axes only. The counterfactuals sit just across the decision
  boundary (margin 0); a more robust flip needs a larger change.
- *Correlated features:* mean, mode, min and max of `total_acc_y` and `gravity_y` are near-copies. SHAP splits credit
  among them and the search has to move several of them, so single-feature statements are unreliable; read by group.
- *Rules:* they only catch feature vectors that no signal can produce. Passing them does not prove a vector is
  realistic, and the catch22 features (other than the histogram modes) have no such rules.
- *Scope:* 94 windows of 9 test subjects, one model, one feature set. We do not know how the phone was mounted, so
  angles are in the phone's own coordinates.
