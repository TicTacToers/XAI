# Group 23 — Explainable AI on UCI HAR

We explain a random forest that recognises six activities (walking, walking upstairs, walking downstairs,
sitting, standing, laying) from smartphone sensor data (UCI Human Activity Recognition). The model uses
489 features computed from the raw accelerometer and gyroscope signals.

- Design choices and why: [docs/DECISIONS.md](docs/DECISIONS.md)
- Code interface for the team: [docs/FOUNDATION.md](docs/FOUNDATION.md)

## Results (test set: 9 subjects not seen in training)
| Model | Accuracy | Macro-F1 |
|---|---|---|
| Most frequent class (baseline) | 0.1822 | 0.0514 |
| Logistic regression (baseline) | 0.9464 | 0.9464 |
| Random forest, our features (main model) | 0.9237 | 0.9230 |
| Random forest, the 561 provided features | 0.9257 | 0.9236 |

Cross-validation of the main model on the train subjects (GroupKFold, 5 folds): 0.9192 ± 0.0458.

## Notebooks and figures
| Part | Notebook | Figures |
|---|---|---|
| Data, features, models | `notebooks/00_foundation.ipynb` | 1–2 |
| Q1 | `notebooks/01_q1.ipynb` | 3–8 |
| Q2 | `notebooks/02_q2.ipynb` | 9, 10 |
| Q2 check | `notebooks/02b_q2_check.ipynb` | 11, 12 |
| Q3 | `notebooks/03_q3.ipynb` | Q3.1–Q3.4 (to be renumbered) |

## Run in Google Colab
Open a notebook in Colab and choose *Runtime → Run all*. The notebook downloads the data, installs
what is missing and prints the library versions it uses. If `REPO_URL` in the first code cell is
empty, set it to this repository's URL.

## Run locally (Python 3.12)
```bash
python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .\.venv\Scripts\activate
pip install -r requirements.txt
pip install -q --no-deps aeon==1.6.0 deprecated==3.0.0
pytest -q tests
jupyter nbconvert --to notebook --execute --inplace notebooks/00_foundation.ipynb
```

## Run time
Measured locally with 2 CPU threads: notebook 00 takes 134 s from an empty cache, and notebook 01
takes 139 s after notebook 00 has run. Notebook 02 takes about 115 s after notebook 00 has run
(measured on a Linux machine with 2 CPU threads). Colab's free CPU is slower. With the cache in place, a re-run
takes seconds.

`data/` and `cache/` are created on the first run and are not in the repository. Delete `cache/` to
rebuild everything.

On macOS the logistic regression prints `divide by zero encountered in matmul` warnings. They come
from Apple's maths library and do not affect the results.
