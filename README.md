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
From the official fresh run in Google Colab (9 Dec 2026), Table M1 in `notebooks/00_foundation.ipynb`.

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
Official fresh run (free Google Colab CPU runtime, 9 Dec 2026, `python run_all.py --fresh`, code as on `main`
at commit 86ac5d2): **33.0 min** in total, the sum of each notebook's own "Total run time" line
(33.7 min as measured by `run_all.py`, which includes starting each notebook):
00 7.0 · 01 6.2 · 02 4.0 · 02b 4.3 · 03 3.8 · 04 7.5 min.
An earlier fresh Colab run (2 Dec 2026, commit fbb6513, used for the poster; 39.4 min) gave exactly the same
numbers, tables and figures.

This is more than the brief's guideline of about 15 min. The time goes into the analyses themselves:
- training and tuning the models (00: 5.7 min);
- SHAP for all test windows of the three confused pairs, and its seed-43 check (01: 2.8 + 2.7 min);
- the counterfactual search (02: 2.4 min);
- LIME and the counterfactuals with half the donors (02b: 1.9 + 1.4 min);
- drop-group-and-retrain (03: 2.0 min);
- the cross-validation by person and its SHAP values (04: 4.4 + 2.5 min).

Slow steps are cached in `cache/`, so with the cache in place a re-run takes a few minutes.

`data/` and `cache/` are created on the first run and are not in the repository. Delete `cache/` to
rebuild everything.

On macOS the logistic regression prints `divide by zero encountered in matmul` warnings. They come
from Apple's maths library and do not affect the results.

## Changes after the poster session
After explaining our project during the poster session, we only discussed speeding up the code to bring the
runtime closer to the 15-minute limit. However, after trying to do so, we found that this lower runtime could only
be achieved by assuming a loss of accuracy, so we decided to leave the version from the poster session as
previously approved by Gonzalo.

We also discussed adding a method other than SHAP as one of the checks, for which we already had LIME values in
the Q2 check, and Q3 checks SHAP with grouped permutation importance and retraining without each group, neither of
which uses SHAP.

## Contribution statement
All group members were tasked with developing the solution to one of the questions of the project. After
presenting the solution to each question, we analysed them together and suggested possible changes or
improvements. Finally, we discussed the results and proposed the limitations for each section, then filled the
poster and report sections corresponding to the question each of us worked on.

Question distribution: Joey Fibrich: Q2. Arwin Falah Kohan: Q3 and Q2 check. Martijn Engel: data, baseline and
Q1.
Pablo Legide Vidal: Extra.

All four members have read this statement and agree with it.

*Signed:* Joey Fibrich, Martijn Engel, Arwin Falah Kohan and Pablo Legide Vidal, 11 December 2026.

## AI-use statement
Claude (Anthropic) was used as a coding assistant to implement the experiments and figure plots. It was also used
to synthesise findings from the papers and to understand how the methods taught in class could be applied to our
problem's data.

Grammarly (Superhuman) was also used to help with the correct wording of the report and poster.

The decision of which methods to use and why, as well as the analysis of their results and the basis for the text
in the report, are our own.
