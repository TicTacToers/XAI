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
From the official fresh run in Google Colab (2 Dec 2026), Table M1 in `notebooks/00_foundation.ipynb`.

| Model | Accuracy | Macro-F1 |
|---|---|---|
| Most frequent class (baseline) | 0.1822 | 0.0514 |
| Logistic regression (baseline) | 0.9464 | 0.9464 |
| Random forest, our features (main model) | 0.9240 | 0.9233 |
| Random forest, the 561 provided features | 0.9253 | 0.9233 |

## Notebooks, figures and tables
Each part is its own notebook. Figures and tables carry a prefix per part (M = model, Q1–Q3 = questions,
E = extra), the same labels as on the poster and in the report; figure files are `figures/fig<label>_<name>.png`.

| Part | Notebook | Owner | Figures | Tables |
|---|---|---|---|---|
| Data, features, models | `notebooks/00_foundation.ipynb` | Martijn | M1–M2 | M1 |
| Q1 | `notebooks/01_q1.ipynb` | Martijn | Q1.1–Q1.3 | Q1.1–Q1.2 |
| Q2 | `notebooks/02_q2.ipynb` | Joey | Q2.1–Q2.2 (panels Q2.2a–d also as separate files) | Q2.1–Q2.7 |
| Q2 check | `notebooks/02b_q2_check.ipynb` | Arwin | Q2.3–Q2.4 | Q2.8–Q2.11 |
| Q3 | `notebooks/03_q3.ipynb` | Arwin | Q3.1–Q3.4 | Q3.1–Q3.9 |
| Extra (B) | `notebooks/04_extra.ipynb` | Pablo | E1–E3 (panel E3a also as a separate file) | E1–E6 (+ E4b) |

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

With these commands everything stays in `/content/XAI`: the executed notebooks in `notebooks/`, the figures in
`figures/` and the generated answers in `docs/`. A notebook opened on its own in Colab has no repository around
it, so it first clones one into `/content/Group_23` and writes its figures there.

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
Official fresh run (free Google Colab CPU runtime, 2 Dec 2026, `python run_all.py --fresh`, code as on `main`
at commit fbb6513): **39.4 min** in total, the sum of each notebook's own "Total run time" line:
00 8.4 · 01 7.5 · 02 4.9 · 02b 5.7 · 03 4.4 · 04 8.5 min.

This is more than the brief's guideline of about 15 min. The time goes into the analyses themselves:
- training and tuning the models (00: 6.7 min);
- SHAP for all test windows of the three confused pairs, and its seed-43 check (01: 3.4 + 3.3 min);
- the counterfactual search (02: 2.9 min);
- LIME and the counterfactuals with half the donors (02b: 2.6 + 1.8 min);
- drop-group-and-retrain (03: 2.2 min);
- the cross-validation by person and its SHAP values (04: 5.0 + 2.8 min).

Slow steps are cached in `cache/`, so with the cache in place a re-run takes a few minutes.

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
