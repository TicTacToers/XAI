# Group 23 — Explainable AI on UCI HAR

We explain a random forest that recognises six activities (walking, walking upstairs, walking downstairs,
sitting, standing, laying) from smartphone sensor data, using 489 features computed from the raw signals.

**Members** (Group 23, Explainable AI ML755N, HT2026): Joey Fibrich, Martijn Engel, Arwin Falah Kohan,
Pablo Legide Vidal.

**Dataset:** UCI Human Activity Recognition Using Smartphones (Anguita et al., 2013; UCI dataset 240,
CC BY 4.0). 30 people with a smartphone at the waist; 2.56-s windows of 9 signals; 6 activities. Official split
by person: 21 train subjects (7,352 windows), 9 test subjects (2,947 windows). The code downloads the data.

## How to run
One command runs the six notebooks in order (00 → 04) and saves their outputs in them. `--fresh` first
deletes `cache/`, so everything is recomputed.

**Google Colab** (fresh CPU runtime):
```
!git clone -q https://github.com/TicTacToers/XAI.git
%cd XAI
!python run_all.py --fresh
```
The notebooks install what Colab lacks (aeon, shap, lime, without dependencies so Colab does not restart).
A single notebook can also be opened in Colab and run with *Runtime → Run all*.

**Locally** (Python 3.12):
```bash
python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .\.venv\Scripts\activate
pip install -r requirements.txt
pip install -q --no-deps aeon==1.6.0 deprecated==3.0.0 lime==0.2.0.1
python run_all.py --fresh
```

## Run time
**33.0 min** on a fresh free Colab CPU runtime (9 Dec 2026, commit 86ac5d2): 00 7.0 · 01 6.2 · 02 4.0 ·
02b 4.3 · 03 3.8 · 04 7.5 min (each notebook prints its own total). With the cache in place, a re-run takes a
few minutes.

This is more than the brief's guideline of about 15 min. The time goes into the analyses themselves:
training and tuning the models (5.7 min), SHAP for the confused pairs and its seed-43 check (2.8 + 2.7 min),
the counterfactual search (2.4 min), LIME and the counterfactuals with half the donors (1.9 + 1.4 min),
drop-group-and-retrain (2.0 min), and the cross-validation by person with its SHAP values (4.4 + 2.5 min).
We kept the version shown at the poster session (see *Changes after the poster session*), so the notebooks in
this repository are saved with the outputs of the run above.

## Results (test set: 9 people not seen in training)
Table M1 in `notebooks/00_foundation.ipynb`.

| Model | Accuracy | Macro-F1 |
|---|---|---|
| Most frequent class (baseline) | 0.1822 | 0.0514 |
| Logistic regression (baseline) | 0.9464 | 0.9464 |
| Random forest, our features (main model) | 0.9240 | 0.9233 |
| Random forest, the 561 provided features | 0.9253 | 0.9233 |

## Notebooks, figures and tables
Every figure, table and number in the poster and the report comes from these notebooks, with the same label
(M = model, Q1–Q3 = questions, E = extra). Figure files are `figures/fig<label>_<name>.png`.

| Part | Notebook | Owner | Figures | Tables |
|---|---|---|---|---|
| Data, features, models | `notebooks/00_foundation.ipynb` | Martijn | M1–M2 | M1 |
| Q1 | `notebooks/01_q1.ipynb` | Martijn | Q1.1–Q1.3 | Q1.1–Q1.2 |
| Q2 | `notebooks/02_q2.ipynb` | Joey | Q2.1–Q2.2 (panels Q2.2a–d also as separate files) | Q2.1–Q2.7 |
| Q2 check | `notebooks/02b_q2_check.ipynb` | Arwin | Q2.3–Q2.4 | Q2.8–Q2.11 |
| Q3 | `notebooks/03_q3.ipynb` | Arwin | Q3.1–Q3.4 | Q3.1–Q3.9 |
| Extra (B) | `notebooks/04_extra.ipynb` | Pablo | E1–E3 (panel E3a also as a separate file) | E1–E6 (+ E4b) |

- **Seeds:** all random seeds are fixed in the code (mainly 42; 43 for the second forest of the robustness checks).
- **Versions:** each notebook prints the versions it used; `requirements.txt` pins them for a local run.
- **Design choices** and why: [docs/DECISIONS.md](docs/DECISIONS.md). Code interface:
  [docs/FOUNDATION.md](docs/FOUNDATION.md). `docs/Q2_ANSWER.md` and `docs/EXTRA_ANSWER.md` are written by the code.
- Shared code in `src/`, tests in `tests/` (`pytest -q tests`). `data/` and `cache/` are created on the first run.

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

Question distribution: Joey Fibrich: Q2. Arwin Falah Kohan: Q3 and Q2 check. Martijn Engel: data, baseline and Q1.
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
