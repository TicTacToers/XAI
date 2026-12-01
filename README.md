# Group 23 — Explainable AI on UCI HAR

We explain a random forest that recognises six activities (walking, walking upstairs, walking downstairs,
sitting, standing, laying) from smartphone sensor data (UCI Human Activity Recognition). The model uses
489 features computed from the raw accelerometer and gyroscope signals.

- Design choices and why: [docs/DECISIONS.md](docs/DECISIONS.md)
- Code interface for the team: [docs/FOUNDATION.md](docs/FOUNDATION.md)

## Members
Group 23, Explainable AI (ML755N), HT2026: Joey Fibrich, Martijn Engel, Arwin Falah Kohan, Pablo Legide Vidal.

## Dataset
UCI Human Activity Recognition Using Smartphones (Anguita et al., 2013; UCI dataset 240, licence CC BY 4.0).
30 volunteers with a smartphone at the waist; 2.56-s windows (128 samples at 50 Hz) of 9 signals (body and total
acceleration, angular velocity, x/y/z); 6 activities. Official split by person: 21 train subjects (7,352 windows),
9 test subjects (2,947 windows). The data is downloaded by the code (`src/data.py`).

## Results (test set: 9 subjects not seen in training)
_To be replaced by the numbers of the official fresh Colab run._

| Model | Accuracy | Macro-F1 |
|---|---|---|
| Most frequent class (baseline) | 0.1822 | 0.0514 |
| Logistic regression (baseline) | 0.9464 | 0.9464 |
| Random forest, our features (main model) | 0.9237 | 0.9230 |
| Random forest, the 561 provided features | 0.9257 | 0.9236 |

Cross-validation of the main model on the train subjects (GroupKFold, 5 folds): 0.9192 ± 0.0458.

## Notebooks, figures and tables
Each part is its own notebook. Figures and tables carry a prefix per part (M = model, Q1–Q3 = questions,
E = extra), the same labels as on the poster and in the report; figure files are `figures/fig<label>_<name>.png`.

| Part | Notebook | Owner | Figures | Tables |
|---|---|---|---|---|
| Data, features, models | `notebooks/00_foundation.ipynb` | Martijn | M1–M2 | M1 |
| Q1 | `notebooks/01_q1.ipynb` | Martijn | Q1.1–Q1.3 | Q1.1–Q1.2 |
| Q2 | `notebooks/02_q2.ipynb` | Joey | Q2.1–Q2.2 (panels Q2.2a–d also as separate files) | Q2.1–Q2.7 |
| Q2 check | `notebooks/02b_q2_check.ipynb` | Arwin | Q2.3–Q2.4 | Q2.8–Q2.11 |
| Q3 | `notebooks/03_q3.ipynb` | Arwin | Q3.1–Q3.4 | Q3.1–Q3.10 |
| Extra (B) | `notebooks/04_extra.ipynb` | Pablo | E1–E5 | E1–E8 |

## How to run: one command
`run_all.py` runs the six notebooks in order (00 → 04), each in a fresh Python session, saves their outputs
into the notebooks and prints the run time of each. `--fresh` first deletes `cache/`, so everything is
recomputed; the official numbers come from one such run.

**Google Colab** (fresh runtime, CPU is enough; a GPU does not help, nothing uses it):
```
!git clone -q https://github.com/TicTacToers/XAI.git
%cd XAI
!python run_all.py --fresh
```
The notebooks download the data, install aeon, shap and lime (without dependencies, so Colab does not
restart) and print the library versions they use. A single notebook can also be opened in Colab and run with
*Runtime → Run all*.

**Locally (Python 3.12):**
```bash
python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .\.venv\Scripts\activate
pip install -r requirements.txt
pip install -q --no-deps aeon==1.6.0 deprecated==3.0.0 lime==0.2.0.1
pytest -q tests
python run_all.py --fresh
```

## Run time
_To be replaced by the times of the official fresh Colab run._ A local test from an empty cache, limited to
2 CPU cores, took 32.5 min: 00 6.7 · 01 4.9 · 02 2.8 · 02b 3.9 · 03 4.9 · 04 9.4 min. With the cache in
place, a re-run takes a few minutes.

`data/` and `cache/` are created on the first run and are not in the repository. Delete `cache/` to
rebuild everything.

On macOS the logistic regression prints `divide by zero encountered in matmul` warnings. They come
from Apple's maths library and do not affect the results.

## Contribution statement
_TODO: who did what, agreed and signed by all members (brief, section 8)._

| Member | Contribution |
|---|---|
| Joey Fibrich | _TODO_ |
| Martijn Engel | _TODO_ |
| Arwin Falah Kohan | _TODO_ |
| Pablo Legide Vidal | _TODO_ |

Agreed and signed by: _TODO (all four members, with date)._

## AI-use statement
_TODO: which generative-AI tools each member used, for what, and for which parts (brief, section 8)._

| Member | Tools | What for | Parts |
|---|---|---|---|
| Joey Fibrich | _TODO_ | _TODO_ | _TODO_ |
| Martijn Engel | _TODO_ | _TODO_ | _TODO_ |
| Arwin Falah Kohan | _TODO_ | _TODO_ | _TODO_ |
| Pablo Legide Vidal | _TODO_ | _TODO_ | _TODO_ |
