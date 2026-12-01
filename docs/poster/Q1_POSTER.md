# On poster

## Q1 · What separates the activities, and why are some confused?

**Tilt matters most for still postures; movement and rotation signals stand out for walking. Mix-ups mostly happen
when sensor values look alike: similar tilt (sitting/standing) or less varied movement (downstairs).**

### What separates them?

![Fig. Q1.2: heatmap of the average SHAP contribution of each signal group to each activity](../../figures/figQ1_2_shap_class_by_signal.png)

*Fig. Q1.2 · Darker = larger contribution (size, not direction)*

- **Still:** orientation 0.131–0.262 (walking activities: 0.055–0.083)
- **Walking activities:** movement + rotation

### Why are some confused?

![Fig. Q1.3: distributions of the top three features for the three most-confused pairs of activities](../../figures/figQ1_3_confused_pairs.png)

*Fig. Q1.3 · Shapes = true class; circles = mix-ups*

- **Sitting → standing:** 78 of 93 errors within standing's range
- **Downstairs → walking / upstairs:** less variation in movement

### Can we trust it?

- **Check (forest retrained with seed 43):** groups stable (ρ = 0.985); sitting/standing top 3: only 1 of 3 match,
  but all measure y-axis gravity
- **Limit:** similar features share SHAP credit; not causal

<sub>TreeSHAP (shap 0.49.1, tree_path_dependent; reference: training data in the trees) · class probabilities ·
random forest, 500 trees, seed 42 · Fig. Q1.2: 300 stratified test windows, grouped mean |SHAP| · Fig. Q1.3: all test windows
per pair, mean |SHAP(A) − SHAP(B)|</sub>

---

# Study guide

## Q1 in 30 seconds

We used SHAP to see which sensor signals the random forest relies on. Tilt matters more for lying, sitting and standing
than for walking. For the walking activities, the strongest single signals measure movement or rotation. Most mix-ups
we looked at happen when a window's values resemble those of the other activity. To check that the explanation is
stable, we trained the forest again with a different random seed and repeated the analysis.

## What to say at the poster

1. **The question:** "We wanted to know which signals the model uses to tell the activities apart, and why it
   sometimes mixes them up."
2. **Point to Fig. Q1.2:** "Darker means a larger contribution. Follow the orientation column: it's darker for the still
   postures than for walking. For walking, the strongest single signals measure movement or rotation."
3. **Point to the top row of Fig. Q1.3:** "The circles are mistakes. Most sitting windows mistaken for standing have y-axis
   values that also occur in standing. The exception is 15 windows, all from subject 10."
4. **Point to `body_acc_mag__std` (row 2, right; row 3, left):** "Walking downstairs usually varies more. When it
   varies less, it can look like walking or walking upstairs."
5. **Finish with the check:** "We retrained the forest with another seed. The main pattern stayed the same, but the
   exact feature order didn't. So we trust the pattern more than the order of individual features."

### Numbers to know

| Topic | Result |
|---|---|
| Strongest single signals for walking | Walking: `total_acc_mag` 0.054; upstairs: `body_gyro_z` 0.048; downstairs: `body_acc_mag` 0.044 |
| Sitting → standing | 93 errors: 78 within the standing range, 15 below it (all subject 10) |
| Downstairs → walking | 31 errors; median `body_acc_mag__std`: errors 0.144, correct walking 0.114, correct downstairs 0.203 |
| Downstairs → upstairs | 26 errors; median `body_acc_mag__std`: errors 0.136, correct upstairs 0.133 |
| Check: signal groups | ρ = 0.985, same top five; ranks 3 and 4 swap |
| Check: confused pairs | ρ = 0.949–0.963; top-three overlap: sitting/standing 1/3, downstairs/walking 3/3, downstairs/upstairs 2/3 |

## What we did

1. **Started with the main model:** a random forest using 489 features from 2.56-second sensor windows. We explained
   its predictions on test subjects it had never seen.
2. **Found what separates the activities:** we calculated SHAP values for 300 test windows and added them up by signal
   (Fig. Q1.2).
3. **Looked at the mistakes:** we took the three most-confused pairs, found the features that best separate each pair
   for the model, and compared their values (Fig. Q1.3).
4. **Checked the result:** we repeated the SHAP analysis on a forest trained with seed 43.

## How SHAP works

For each window and activity, SHAP starts from the model's average output (the base value). It then gives each feature
a positive or negative contribution. Together, they explain the prediction:

**base value + all SHAP values = predicted probability**

TreeSHAP is a fast way to calculate this for tree models. Our base value comes from the training data stored in the
trees. Many of our features are near-copies, so SHAP splits the credit between them. That's why we add the SHAP values
**by group**, then take the absolute value and average over the windows. Because we add first, positive and negative
contributions within a group can cancel out.

## How to read Fig. Q1.2

- **Rows** are activities, **columns** are signals, and **darker** means a larger average contribution.
- It shows the **size** of the contribution, not whether it raises or lowers the probability.
- **Orientation** combines the x, y and z axes of gravity and total acceleration, which tell us about phone tilt. It
  overlaps with six other columns and contains more features, so compare its value between activities. Total
  acceleration also contains some movement.
- **Tilt isn't everything:** the strongest single signal for standing is total acceleration magnitude (0.059), which
  doesn't measure the direction of tilt.

## How to read Fig. Q1.3

Each row is a confused pair, and each column is one of its top three features. To rank them, we took the difference
between each feature's SHAP values for the two activities, then averaged its absolute size over all test windows of
the pair.

The wider the shape, the more windows have that value. The middle line is the median of **all** windows of that true
class, and the ends are the lowest and highest values. The circles are the mistakes. The medians under
"Numbers to know" use only **correctly classified** windows, so they can differ slightly from the middle lines.

- **Sitting and standing:** `total_acc_y__mode_5` is the midpoint of the fullest of five histogram bins, so it is a
  typical y-axis acceleration value. For these still postures, it mostly reflects gravity and therefore tilt. Most
  sitting → standing mistakes fall within the standing range. The 15 windows from subject 10 have even lower values
  than any standing test window. Low values are more typical of standing than sitting, but overlap doesn't explain
  these 15, and Q1 doesn't show why they occur.
- **Walking downstairs:** `body_acc_mag__std` measures how much the strength of body acceleration varies. It usually
  varies more when walking downstairs. In the mistakes it varies less, so they look more like walking or walking
  upstairs. It ranks third for downstairs/walking and first for downstairs/upstairs.

## What the check tells us

Only the forest's random seed changed; the data, settings and explained windows stayed the same. **Spearman's ρ**
compares two rankings, where 1 means the same order. The high values show that the overall rankings are stable.

For sitting/standing, only one of the top three features stayed the same. The new ones still measure the y-axis
gravity level, so near-copies swapped places. **The broader pattern is more reliable than the exact feature order.**
This is a sensitivity test, not a second method: both runs use TreeSHAP, so it can't prove that SHAP is right. It also
doesn't retest the overlap in Fig. Q1.3.

## What we can't claim

- **No causes:** we explain how this model predicts activities, not why people move as they do.
- **No overall winner between tilt and movement:** the answer depends on how we group the features. Q3 tests this.
- **No full explanation of every mistake:** we looked at individual features for three pairs, using nine test subjects.

## How it connects to Q2 and Q3

- **Q2** looks more closely at sitting → standing mistakes and finds small changes that would correct them.
- **Q3** compares our model with one that uses the 561 provided features. It also links tilt to still postures and
  movement to walking.
