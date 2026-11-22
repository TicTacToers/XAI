# Foundation: public interface

Everything else in `src/` is internal and may change. These signatures are the ones to build on.
All functions cache their results in `cache/` and rebuild the cache when it is missing.

```python
from src.config import SEED, CLASS_NAMES, LABEL_NAMES, FIG_DIR, CACHE_DIR
from src.data import load, SIGNALS
from src.features import get_features, feature_groups, FEATURE_SIGNALS
from src.provided import get_provided, provided_groups, provided_group
from src.model import get_models, evaluate
```

## Constants (`src.config`)
| Name | Value |
|---|---|
| `SEED` | `42` |
| `CLASS_NAMES` | `{1:'WALKING', 2:'WALKING_UPSTAIRS', 3:'WALKING_DOWNSTAIRS', 4:'SITTING', 5:'STANDING', 6:'LAYING'}` |
| `LABEL_NAMES` | class names in label order 1..6 |
| `FS` | `50` (Hz) |

## Raw data (`src.data`)
```python
X, y, subject = load(split)   # split in {"train", "test"}
```
| Return | train | test |
|---|---|---|
| `X` float64 | `(7352, 9, 128)` | `(2947, 9, 128)` |
| `y` int, values 1..6 | `(7352,)` | `(2947,)` |
| `subject` int | `(7352,)`, 21 subjects | `(2947,)`, 9 subjects (disjoint from train) |

Channel order of `X` = `SIGNALS` =
`body_acc_x, body_acc_y, body_acc_z, body_gyro_x, body_gyro_y, body_gyro_z, total_acc_x, total_acc_y, total_acc_z`.

Rows of `X`, `y`, `subject`, `get_features(split)` and `get_provided(split)` are aligned (same order).

## Our features (`src.features`)
```python
F = get_features(split)                 # pd.DataFrame, train (7352, 489), test (2947, 489)
groups = feature_groups(F.columns)      # {column: (signal, family)}
```
* Column name: `"{signal}__{feature}"`, e.g. `body_acc_x__bp_1_3hz`, `gravity_z__mean`, `body_gyro_mag__dfa`.
* `signal` is one of the 15 `FEATURE_SIGNALS`: the 9 `SIGNALS`, `gravity_x/y/z` (= total_acc − body_acc)
  and `body_acc_mag`, `body_gyro_mag`, `total_acc_mag` (Euclidean norm over x, y, z).
* `family` is one of:
  * `catch22`: the 22 aeon `Catch22` features (aeon short names, e.g. `dfa`, `acf_timescale`);
  * `stats`: `mean, std, min, max, iqr, energy` (energy = mean of x²);
  * `bandpower`: relative Welch power (fs = 50 Hz, 128-sample Hann window) in
    `bp_0_1hz, bp_1_3hz, bp_3_8hz, bp_8_15hz, bp_15_25hz`. The five values sum to 1 per signal.
* Train and test have identical columns, no NaN/inf, unique names. Constant/NaN columns are
  decided on train only; currently the 6 dropped columns are `gravity_{x,y,z}__high_fluctuation` and
  `gravity_{x,y,z}__periodicity` (constant). 489 = 15 × 33 − 6.
* `make_features(X)` computes all 495 features for any `(n, 9, 128)` array (e.g. perturbed windows)
  and drops nothing. Use `make_features(X)[get_features("train").columns]` to match the trained models.

## Provided 561 features (`src.provided`)
```python
P = get_provided(split)            # pd.DataFrame, train (7352, 561), test (2947, 561)
pgroups = provided_groups()        # {name: (family, domain)} for all 561 names
provided_group("fBodyAccMag-mean()")   # -> ("*Mag", "frequency")
```
* Names come from `features.txt`. Only 477 are distinct, so repeats get `__dup1`, `__dup2`, ... in file order.
* `family` ∈ `tBodyAcc, tGravityAcc, tBodyAccJerk, tBodyGyro, tBodyGyroJerk, *Mag, fBody*, angle`.
  `*Mag` covers magnitude signals in both domains (tBodyAccMag, fBodyAccMag, ...); `fBody*` covers the
  remaining frequency-domain features.
* `domain` ∈ `time, frequency, angle`.

## Trained models (`src.model`)
```python
models = get_models()   # dict; trains on the train split or loads from cache/
```
| Key | Model | Input | Cache file |
|---|---|---|---|
| `most_frequent` | `DummyClassifier(strategy="most_frequent")` | `get_features` | `model_baselines.joblib` |
| `logreg` | `Pipeline(StandardScaler, LogisticRegression(max_iter=5000))` | `get_features` | `model_baselines.joblib` |
| `rf_main` | `RandomForestClassifier(n_estimators=500, random_state=42, max_features="sqrt", min_samples_leaf=3)` | `get_features` | `model_main.joblib` |
| `rf_provided` | same RF hyperparameters as `rf_main` | `get_provided` | `model_provided.joblib` |

All models predict labels 1..6 and expose `predict_proba` with `classes_ == [1, ..., 6]`.
`rf_main.tuning_` holds `best_params` and the tuning CV table. Tuning: GroupKFold(5) on subject over
`max_features ∈ {sqrt, 0.1}` × `min_samples_leaf ∈ {1, 3}`, using a 100-tree forest for speed.

```python
cv = cv_main(F_train, y_train, subject_train, params)  # {'scores': (5,), 'mean': float, 'std': float}
```
GroupKFold(5)-by-subject accuracy of the 500-tree main RF (cached in `cv_main.joblib`).

## Evaluation
```python
res = evaluate(model, F, y)
```
| Key | Type / shape |
|---|---|
| `accuracy` | float |
| `macro_f1` | float |
| `per_class` | DataFrame `(6, 4)`, index = class names, columns `precision, recall, f1, support` |
| `confusion` | ndarray `(6, 6)`, counts; rows = true label 1..6, columns = predicted 1..6 |
| `y_pred` | ndarray `(n,)` |

## Reference results (test set, from `notebooks/00_foundation.ipynb`)
| Model | Accuracy | Macro-F1 |
|---|---|---|
| Most frequent | 0.1822 | 0.0514 |
| LogReg (our features) | 0.9464 | 0.9464 |
| RF (our features) | 0.9237 | 0.9230 |
| RF (561 provided features) | 0.9257 | 0.9236 |

Main RF GroupKFold(5) CV accuracy on train: 0.9192 ± 0.0458.
