# CENG 463 – Take-Home Midterm

Report: `report/main.pdf` (LaTeX source in `report/`). Repository: https://github.com/Ada-nehir/ceng463-midterm

Datasets
* **Adult / Census Income** (Becker & Kohavi, 1996), original train + test files combined
  (48,842 rows): Questions 1, 2, 4 and 5, one fixed split. `data/adult.csv`.
* **Ames Housing** (De Cock, 2011; 2,930 sales): Question 3, own split. `data/ames.csv`.

Both files are included. If one is missing, the code downloads it and verifies its SHA-256 checksum.

## Reproduce

Python 3.13, CPU only. Runtimes measured on a 2-core machine.

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python src/q1_data_preparation.py      # ~3 min   creates results/splits.csv (run first)
python src/q2_classification.py        # ~9 min
python src/q3_regression.py            # ~4 min   Ames; own split and one final test
python src/q4_trees_ensembles.py       # ~43 min  (boosting grids ~19 min)
python src/q4b_grid_edge_check.py      # ~11 min  boosting grid-edge check
python src/q5_selection.py             # ~6 min   writes results/q5_frozen.json
python src/q5_final_test.py            # short    the single Adult test evaluation
cd report && pdflatex main.tex && pdflatex main.tex && pdflatex main.tex
```

Notes
* `q5_final_test.py` refuses to run if `results/q5_test.json` already exists (`--rerun` overrides).
  For the report it was run exactly once, after `q5_frozen.json` had been written.
* Re-running `q5_selection.py` rewrites `q5_frozen.json` with the same content and a new time stamp.
* Some figures can be redrawn from the saved results without refitting:
  `python src/q2_classification.py --figures-only`, `python src/q4_trees_ensembles.py --figures-only`.

## Layout

```
data/                          adult.csv, ames.csv (raw, unchanged)
src/common.py                  loading, cleaning, fixed split, leakage-safe pipelines, Q5 candidates
src/q1_data_preparation.py     Q1 (a)-(e)
src/q2_classification.py       Q2 (a)-(e)              test partition not used
src/q3_regression.py           Q3 (a)-(e)              own split + one final test evaluation
src/q4_trees_ensembles.py      Q4 (a)-(e)              test partition not used
src/q4b_grid_edge_check.py     Q4 boosting grid-edge check
src/q5_selection.py            Q5 (a)-(d) + freeze     test partition not used
src/q5_final_test.py           Q5 (e)                  the only use of the Adult test labels
results/splits.csv             Adult partition label per original row id
results/splits_ames.csv        Ames partition label per PID
results/q*_summary.json        every number quoted in the report
results/q5_frozen.json         frozen candidates, thresholds, weights, rule, selected model, hashes
results/q5_test.json           the final test results
results/tables/                every table as .csv and as the .tex included by the report
results/figures/               every figure as .pdf and .png
results/environment.txt        hardware / software summary
results/*_log.txt              run logs
report/                        main.tex, sections/*.tex, main.pdf
```

## Protocol (summary)

* Exact duplicate rows are removed before splitting (row-wise, no statistics).
* Split first; every imputer, scaler, encoder, selector and target encoder is fitted on
  training rows only (inside each CV training fold, via `sklearn.pipeline.Pipeline`).
* Hyperparameters: 5-fold stratified CV on the training partition (same splitter for all
  candidates); decision thresholds from out-of-fold training predictions.
* Validation partition: evaluation and analysis. Test partition: used once, after freezing.
* Global seed: 42 (`common.SEED`).
