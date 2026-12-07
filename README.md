# CS6140 Term Project: ML for Stock Direction Prediction and Trading Strategy Evaluation

Track 3 — Build a Pipeline for a Real Problem.

Can Logistic Regression, Random Forest, and SVM predict next-day up/down moves of SPY and QQQ,
and does a long-or-cash strategy built on those predictions beat Buy & Hold and a Moving Average
Crossover after transaction costs?

Timing: signals use data up to the close of day t and trade at the open of day t+1
(held to the open of day t+2). The label is defined on the same open-to-open return.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
pytest                                   # leakage and correctness tests
python scripts/run_all.py                # validation only: tune, evaluate on 2022-2023,
                                         # walk-forward over 2019-2023 (about 2 min)
python scripts/run_all.py --final        # frozen design, refit on train+val, evaluate on the
                                         # 2024-2026 test set and the 2024-2026 walk-forward
python scripts/run_all.py --download     # optional: re-download data (default uses data/raw/)
```

The design (models, grids, features, threshold `train_median`, costs) was frozen in commit
`760e037` before the single test run. Re-running `--final` reproduces the committed results
exactly (fixed seeds, committed data snapshot).

## Results

- `results/tables/`: classification, trading (with 0/5/10/20 bps cost sensitivity and
  exposure-matched random baselines), exposure (beta/alpha vs Buy & Hold), RF permutation
  importance, walk-forward folds; `*_val_*` = validation, `*_test_*` = test,
  `wf_val_*` = walk-forward 2019-2023, `wf_test_*` = walk-forward 2024-2026,
  `appendix_threshold_0.5/` = validation results with a fixed 0.5 threshold.
- `results/figures/`: equity curves, Sharpe vs cost, confusion matrices, feature importance,
  walk-forward AUC and Sharpe by year.
- `report/ML_project.pdf`: final report. `notebooks/02_results.ipynb` displays the tables.

## Layout

```
config.yaml        tickers, dates, split points, costs, seed
data/raw/          yfinance downloads (SPY.csv, QQQ.csv)
data/processed/    feature + label tables
src/               data, features, split, models, train, backtest, baselines, metrics,
                   analysis (beta/alpha), walkforward, plots
notebooks/         01_eda (data checks), 02_results (report figures)
scripts/run_all.py end-to-end pipeline
results/           tables/ and figures/
tests/             leakage, exposure and walk-forward tests
report/            final report
```

## Data split

| Set   | Dates                 | Use                         |
|-------|-----------------------|-----------------------------|
| Train | 2015-03 to 2021-12    | fit models                  |
| Val   | 2022-01 to 2023-12    | hyperparameters, design     |
| Test  | 2024-01 to 2026-09    | final evaluation, run once  |
