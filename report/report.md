# Machine Learning for Stock Price Prediction and Trading Strategy Evaluation

CS6140 Term Project, Track 3 (Build a Pipeline for a Real Problem)

<!-- DRAFT. Sections 4-6 are filled in after the single final run on the test set. -->

## 1. Introduction

Can standard classifiers predict whether SPY (S&P 500 ETF) or QQQ (Nasdaq-100 ETF) will go up on
the next trading day, and does a long-or-cash strategy built on those predictions beat simple
alternatives once trading costs are counted? We compare Logistic Regression (a linear baseline),
Random Forest (the main nonlinear model) and an RBF Support Vector Machine against Buy & Hold, a
20/50-day Moving Average Crossover, an Always-Up classifier, and a random strategy that is in the
market on the same share of days as each model.

Daily direction is close to a coin flip for liquid index ETFs, so a near-chance result is the
expected outcome, not a failure. The more useful question is *where* any trading return comes
from. A long-or-cash strategy that is invested most of the time will mostly earn the market's
return, so we decompose each strategy's return into market exposure (beta) and timing skill
(alpha), test the result in a yearly walk-forward, and ask how much cost the strategies can absorb.

## 2. Data and Features

**Data.** Daily OHLCV for SPY and QQQ from Yahoo Finance (`yfinance`, prices adjusted for splits
and dividends), 2015-01-02 to 2026-09-30: 2,953 trading days per ticker, no missing values,
duplicate dates, zero-volume days or inconsistent prices; the longest calendar gap is 4 days
(holiday weekends). A frozen copy of the data is committed in `data/raw/` so results reproduce
without a new download.

**Timing and label.** A signal is computed after the close of day *t*, so the earliest possible
trade is the open of day *t+1*; the position is held to the open of day *t+2*. The label matches
that trade exactly: `y_t = 1` if `Open[t+2] > Open[t+1]`. Training on close-to-close returns while
trading open-to-open would give the model credit for a move it could not have traded.

**Features** (17, all ratios or returns, all backward-looking):

| Group | Features |
|---|---|
| Past returns | close-to-close returns over 1, 2, 3, 5, 10 days |
| Day *t* structure | overnight gap (`Open_t / Close_{t-1} - 1`), intraday move (`Close_t / Open_t - 1`), high-low range / close |
| Trend | deviation of close from its 5/10/20/50-day moving average; MA20 > MA50 flag |
| Momentum | RSI(14), Wilder smoothing |
| Risk / activity | 10- and 20-day return volatility; volume / 20-day average volume |

The "LR (lags only)" model uses just the five past returns, as a "simple price history" reference.

**Split.** Chronological, never shuffled:

| Set | Dates | Rows | Share of up days | Use |
|---|---|---|---|---|
| Train | 2015-03 to 2021-12 | 1,712 | 57.9% | fit |
| Validation | 2022-01 to 2023-12 | 499 | 49.7% (SPY), 50.9% (QQQ) | tune hyperparameters, choose design |
| Test | 2024-01 to 2026-09 | 687 | | final evaluation, run once |

The last two rows of train and of validation are dropped (purged), because their labels use
opens that fall in the next period. Note the shift in base rate: the training period was a
strong bull market (58% up days) while the validation period (which includes the 2022 bear
market) is close to 50%.

## 3. Methods

**Models.** All models are scikit-learn `Pipeline`s with a `StandardScaler` fit on training data
only. Hyperparameters are chosen by validation ROC-AUC (fit on train, score on validation), then
the chosen configuration is refit on train + validation before predicting the test period.

| Model | Grid |
|---|---|
| Logistic Regression | C in {0.001, 0.01, 0.1, 1, 10} |
| Random Forest (300 trees) | max_depth in {3, 5, 8}, min_samples_leaf in {20, 50, 100} |
| SVM (RBF, Platt-scaled probabilities) | C in {0.1, 1, 10}, gamma in {scale, 0.01} |

**Decision threshold.** TODO after freeze: fixed 0.5, or the median predicted probability on each
model's own fit data. With a 0.5 threshold every model inherits the training period's 58% up
rate and predicts "up" on 90-100% of days, which makes the strategy almost identical to Buy & Hold.

**Backtest.** Long-or-cash, no leverage or shorting. Daily return = position x open-to-open return,
with `position = signal.shift(2)` so that a signal from the close of day *t* earns
`Open[t+2] / Open[t+1] - 1`. Costs of 5 bps per side are charged on every change in position;
sensitivity is reported at 0, 5, 10 and 20 bps. Every strategy, including the baselines, goes
through the same backtest function.

**Is it just market exposure?** For each strategy we regress its daily net return on the Buy &
Hold return, `r_s = alpha + beta * r_m + e`, with Newey-West (5 lag) standard errors. Beta measures
how much of the return is market exposure; alpha (annualized) and its t-statistic measure timing
skill net of costs. We also report the information ratio of the return in excess of Buy & Hold,
the average market return on days the strategy was invested vs. in cash (a skilful timer is in on
better-than-average days), and the break-even cost: the per-side cost at which gross alpha would
be used up by turnover. Finally, each model is compared with 100 random long-or-cash strategies
invested on the same share of days; `model_beats_share` is the share of those it beats on Sharpe.

**Walk-forward.** To check that results are not an artifact of one split, we also run a yearly
expanding-window walk-forward. For test year *Y*, hyperparameters are tuned by fitting on all
data before *Y-1* and scoring on *Y-1*, the chosen model is refit on all data before *Y*, and
year *Y* is predicted. Design choices were made on the 2019-2023 folds; the 2024-2026 folds are run
once, together with the final test.

**Leakage tests** (`pytest`): features are unchanged when future prices change; a signal cannot
earn the return of the day it was computed; the label equals the traded return's sign; splits are
chronological and purged; the exposure decomposition recovers beta = 1 for Buy & Hold and
beta = 0.5 for a random half-time strategy; every walk-forward fit ends before the year it predicts.

## 4. Results

TODO after the final run.

## 5. Error Analysis and Discussion

TODO after the final run.

## 6. Limitations and Conclusion

TODO after the final run.
