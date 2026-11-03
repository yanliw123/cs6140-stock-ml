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
python scripts/run_all.py      # full pipeline, writes to results/
pytest                         # leakage checks
```

## Layout

```
config.yaml        tickers, dates, split points, costs, seed
data/raw/          yfinance downloads (SPY.csv, QQQ.csv)
data/processed/    feature + label tables
src/               data, features, split, models, train, backtest, baselines, metrics, plots
notebooks/         01_eda (data checks), 02_results (report figures)
scripts/run_all.py end-to-end pipeline
results/           tables/ and figures/
tests/             leakage tests
report/            final report
```

## Data split

| Set   | Dates                 | Use                         |
|-------|-----------------------|-----------------------------|
| Train | 2015-03 to 2021-12    | fit models                  |
| Val   | 2022-01 to 2023-12    | hyperparameters, threshold  |
| Test  | 2024-01 to 2026-09    | final evaluation, run once  |
