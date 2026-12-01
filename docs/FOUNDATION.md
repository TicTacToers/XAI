# Code interface

The functions to build on. Slow results are cached in `cache/` and rebuilt automatically when missing.

```python
from src.config import SEED, CLASS_NAMES, LABEL_NAMES, FIG_DIR, CACHE_DIR
from src.data import load, SIGNALS
from src.features import get_features, make_features, feature_groups, FEATURE_SIGNALS
from src.provided import get_provided, provided_groups
from src.model import get_models, evaluate
from src.explain import grouped_importance, groups_by_signal, groups_by_family
```

## Constants
- `SEED = 42`
- `CLASS_NAMES = {1: 'WALKING', 2: 'WALKING_UPSTAIRS', 3: 'WALKING_DOWNSTAIRS', 4: 'SITTING', 5: 'STANDING', 6: 'LAYING'}`
- `LABEL_NAMES`: the class names in label order 1–6

## Raw data
```python
X, y, subject = load("train")   # or "test"
```
| | train | test |
|---|---|---|
| `X` (windows × signals × samples) | `(7352, 9, 128)` | `(2947, 9, 128)` |
| `y` (labels 1–6) | `(7352,)` | `(2947,)` |
| `subject` | 21 subjects | 9 other subjects |

The 9 signals in `X` are `SIGNALS`. Rows of `load`, `get_features` and `get_provided` are in the same order.

## Our features
```python
F = get_features("train")          # DataFrame (7352, 489); test: (2947, 489)
groups = feature_groups(F.columns) # {column: (signal, family)}
```
- Columns are named `"{signal}__{feature}"`, e.g. `body_acc_x__bp_1_3hz`, `gravity_z__mean`.
- `signal`: one of the 15 `FEATURE_SIGNALS`. `family`: `catch22`, `stats` or `bandpower`.
- For new or changed windows: `make_features(X)[F.columns]`.

## Provided 561 features
```python
P = get_provided("train")          # DataFrame (7352, 561); test: (2947, 561)
pgroups = provided_groups()        # {name: (family, domain)}
```
These are scaled to [−1, 1] by the dataset authors, so they are not in physical units. For anything
about physical plausibility (e.g. counterfactuals), use our features, which are computed from the raw signals.

## Models
```python
models = get_models()   # trains once, then loads from cache/
```
| Key | Model | Input |
|---|---|---|
| `most_frequent` | most-frequent-class baseline | `get_features` |
| `logreg` | StandardScaler + LogisticRegression | `get_features` |
| `rf_main` | RandomForest, 500 trees, `max_features="sqrt"`, `min_samples_leaf=3` | `get_features` |
| `rf_main_seed43` | `rf_main` retrained with seed 43 (same data and settings); shared by the checks of Q1, the Q2 check and Q3 | `get_features` |
| `rf_provided` | same random forest | `get_provided` |

All models predict labels 1–6 and have `predict_proba`.

## Evaluation
```python
res = evaluate(model, F, y)
```
Returns `accuracy`, `macro_f1`, `per_class` (precision / recall / f1 / support per class), `confusion`
(6 × 6 counts; rows = true class, columns = predicted class) and `y_pred`.

## Grouped importance (shared by the team)
```python
groups = groups_by_signal(F.columns)   # 15 signals + an extra "orientation" group
groups = groups_by_family(F.columns)   # catch22, stats, bandpower
imp = grouped_importance(model, F, y, groups)
```
Grouped SHAP importance on a stratified sample of 300 rows. Returns a DataFrame with `group`, `mean`,
`sem` (standard error) and `n_features`, most important first. Works for any tree model and feature
set; takes about 3 s for the main random forest.

The other Q1 helpers (`tree_shap`, `group_shap`, `shap_importance`, `surrogate_tree`, `h_statistic`,
`ale`) are documented in their docstrings in `src/explain.py`.

## Q2 helpers (wrong predictions, counterfactuals, plausibility)
```python
from src import q2

errors = q2.misclassified(model, F, y, subject)                 # one row per wrong window: row, true, pred, ...
cases  = q2.pick_cases(errors, true, pred)                      # most confident, typical, closest call
scale  = q2.mad_scale(F_train[np.isin(y_train, [true, pred])])  # MAD per feature, for the MAD-L1 distance
donors = q2.donor_pool(model, F_train, y_train, true)           # real train windows the model assigns to `true`
cf     = q2.counterfactual(model, F.iloc[row], true, donors, scale, k_donors=2)
checks = q2.check_plausibility(F.iloc[row], cf["x_cf"], F_train[y_train == true], q2.fit_limits(F_train), scale)
rot    = q2.rotation_counterfactual(model, X[row], true, lambda X: make_features(X)[F.columns])
res    = q2.analyse_pair(model, F_train, y_train, F, y, subject, true, pred, X_raw=X,
                         featurize=lambda X: make_features(X)[F.columns])   # all of the above for one confusion
```
- `cf` is a dict: `found`, `x_cf`, `changes` (feature, from, to, delta, delta_in_mad), `distance`,
  `n_changed`, `nun_distance` (MAD-L1 distance to the nearest unlike neighbour).
- For sensitivity checks, `counterfactual` takes `seed` and `donor_frac` (a random share of the donors)
  and `margin` (0 = just across the decision boundary; larger = a more robust flip).
- Call `model.set_params(n_jobs=1)` first: the search makes many small predict calls and is about
  4 times faster with one thread.
- `q2.RULES` lists the plausibility rules; `q2.physical_rules_table(F)` checks a whole feature table.
