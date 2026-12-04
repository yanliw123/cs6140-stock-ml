# AGENT.md

Guidance for AI coding assistants working in this repository.

## Project

CS6140 Machine Learning term project. Predict whether SPY / QQQ close higher on the next trading
day using daily Yahoo Finance data (2015-01 to 2026-09), turn predictions into a long-or-cash
strategy, and compare against Buy & Hold, a 20/50 Moving Average Crossover, an exposure-matched
random baseline, and an Always-Up classifier. The key question is what nonlinear models add beyond
simple price history and baselines after costs. Models: Logistic Regression (linear baseline) and Random Forest (main nonlinear model); SVM (RBF) is optional. Tools: Python, pandas,
scikit-learn, yfinance, matplotlib. Runs on a laptop CPU; no deep learning, no GPU.

## Layout

- `config.yaml` — single source of truth for tickers, dates, split points, costs, seed.
- `src/` — all reusable logic. Notebooks import from `src/`; they do not reimplement it.
  - `data.py` download/cache/check, `features.py` features + label, `split.py` chronological split,
    `models.py` pipelines + grids, `train.py` tuning, `backtest.py` strategy returns,
    `baselines.py`, `metrics.py`, `analysis.py` (beta/alpha vs Buy & Hold), `walkforward.py`,
    `plots.py`.
- `scripts/run_all.py` — end-to-end pipeline writing to `results/`.
- `tests/` — leakage and correctness tests (`pytest`).
- `notebooks/` — EDA and report figures only.
- `report/` — final write-up.

## Non-negotiable rules (look-ahead bias and leakage)

1. Feature row `t` uses only data available at the close of day `t`. Only backward-looking
   `rolling`, `shift(k>0)`, `pct_change`. Never `shift(-k)` in features.
2. Trade timing: the signal for day t is computed after the close of day t, so the earliest trade
   is the **open of day t+1**. The position is held from open t+1 to open t+2. Today's close can
   never justify a trade at or before today's close.
3. Label matches the trade: `y_t = 1 if Open[t+2] > Open[t+1] else 0` (adjusted prices). Drop the
   last two rows.
4. Backtest uses open-to-open returns and `position = signal.shift(2)`. Costs are charged on
   `abs(position.diff())`. All strategies, including baselines, go through `src/backtest.backtest`.
5. Splits are chronological by date. Never shuffle; never use `train_test_split(shuffle=True)` or
   plain `KFold`. Use the validation set, `PredefinedSplit`, or `TimeSeriesSplit`.
6. Scalers and any fitted transform live inside an sklearn `Pipeline`, fit on training data only.
7. The test set (after `val_end`) is used once, at the end; the design was frozen in commit 760e037
   before that run. Do not tune features, hyperparameters,
   or thresholds based on test results.
8. Use ratios/returns as features, not raw price levels.

## Conventions

- Python 3.10+, type hints, short docstrings. Functions over classes unless state is needed.
- Read parameters from `config.yaml`; no hard-coded dates, tickers, or costs.
- Fix `random_state` from config for every stochastic component.
- Dates are a `DatetimeIndex`; keep data sorted ascending.
- Results go to `results/tables/*.csv` and `results/figures/*.png`, named by ticker
  (e.g. `metrics_SPY.csv`, `equity_curve_QQQ.png`).
- Metrics: accuracy, precision, recall (positive = up), ROC-AUC, share predicted up; cumulative
  return, annualized Sharpe (sqrt(252), rf from config), max drawdown, number of trades.
- Train and report SPY and QQQ separately.

## Workflow

Build the simplest end-to-end version first (Logistic Regression on SPY through backtest), then add
Random Forest, SVM, and QQQ. Add a test in `tests/` for any new feature or backtest logic that could
leak future information. Run `pytest` before committing.

## Out of scope

Intraday data, short selling, leverage, deep learning, live trading, external paid data.
