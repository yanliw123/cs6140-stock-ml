# Machine Learning for Stock Price Prediction and Trading Strategy Evaluation

CS6140 Term Project, Track 3 (Build a Pipeline for a Real Problem)

## Abstract

We build a leakage-safe pipeline for a question that is easy to get wrong: can machine learning
time daily entries into SPY and QQQ well enough to beat simple strategies after costs? Signals are
formed at the close and traded at the next open, the label is the exact return of that trade, the
design was frozen before a single run on a 2024-2026 test set, and every strategy goes through the
same cost-aware backtest. Logistic Regression, Random Forest and SVM rank next-day moves at chance
level (test ROC-AUC 0.47-0.53). A beta/alpha decomposition shows that the returns these strategies
do earn come from market exposure (beta 0.3-0.7), not from timing: alpha is statistically zero, and
the models do no better than random strategies with the same exposure. A yearly walk-forward and a
0-20 bps cost analysis show this is not an artifact of one split or one cost level. The main
finding is that the share of time invested and the number of trades, not the choice of
classifier, decide how such strategies perform.

## 1. Introduction

Can standard classifiers predict whether SPY (S&P 500 ETF) or QQQ (Nasdaq-100 ETF) will go up on
the next trading day, and does a long-or-cash strategy built on those predictions beat simple
alternatives once trading costs are counted? We compare Logistic Regression (a linear baseline),
Random Forest (the main nonlinear model) and an RBF Support Vector Machine against Buy & Hold, a
20/50-day Moving Average Crossover, an Always-Up classifier, and a random strategy that is in the
market on the same share of days as each model.

**Why the pipeline matters more than the model.** Backtests of daily stock prediction are easy to
make look profitable by accident. Common pitfalls include: a label measured close-to-close while
the trade could only happen at the next open; shuffled train/test splits or K-fold cross-validation
that let the model see the future; scalers fit on the full data; tuning thresholds or features on
the test period; ignoring trading costs; and comparing an often-out-of-market strategy only with
Buy & Hold, which hides whether any edge is timing or simply less risk. Each of these can turn a
coin flip into an apparent edge [1, 2]. Our pipeline is designed so that none of them can occur, and
the `pytest` suite checks the ones that can be checked in code.

**Related work.** The efficient market hypothesis [3] implies that publicly available price
history should carry little exploitable information about the next day's return, although
short-horizon return autocorrelation has been documented [4]. Simple technical rules such as
moving-average crossovers showed predictive power in older US data [5], which is why we include
MA 20/50 as a baseline. More recent work applies tree ensembles and neural networks to equity
returns [6, 7], typically in large cross-sections of stocks and with long-short portfolios; our
setting, timing a single index ETF long-or-cash, is much harder because there is no
cross-sectional spread to exploit. On methodology, we follow the purging and walk-forward
practice of [2] and the warning of [1] that selecting among many backtests inflates apparent
performance.

**Contributions.**

1. A reproducible, leakage-safe pipeline (signal at close *t*, trade at open *t+1*, label = sign
   of that exact trade; chronological purged splits; one shared cost-aware backtest; tests for
   look-ahead), with the design frozen in version control before the test set was used.
2. A direct answer to "is the return just market exposure?": beta/alpha regression against Buy &
   Hold with autocorrelation-robust t-statistics, in- vs out-of-market day returns, break-even cost,
   and comparison with 100 exposure-matched random strategies per model.
3. Robustness checks that matter more than extra indicators: a yearly expanding-window
   walk-forward over 2019-2026 and Sharpe across 0-20 bps per side.
4. A clear negative result: nonlinear models add nothing over a linear model on lagged returns,
   and no model shows timing skill out of sample.

Daily direction is close to a coin flip for liquid index ETFs, so a near-chance result is the
expected outcome. The more useful question is *where* any trading return comes from, and how
reliably a pipeline can tell a real edge from exposure and noise.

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
| Momentum | RSI(14), Wilder smoothing [9] |
| Risk / activity | 10- and 20-day return volatility; volume / 20-day average volume |

The "LR (lags only)" model uses just the five past returns, as a "simple price history" reference.

**Split.** Chronological, never shuffled:

| Set | Dates | Rows | Share of up days | Use |
|---|---|---|---|---|
| Train | 2015-03 to 2021-12 | 1,712 | 57.9% | fit |
| Validation | 2022-01 to 2023-12 | 499 | 49.7% (SPY), 50.9% (QQQ) | tune hyperparameters, choose design |
| Test | 2024-01 to 2026-09 | 687 | 57.1% (SPY), 57.4% (QQQ) | final evaluation, run once |

The last two rows of train and of validation are dropped (purged), because their labels use
opens that fall in the next period. Note the shift in base rate: the training and test periods are strong bull markets (57-58% up
days) while the validation period, which includes the 2022 bear market, is close to 50%.

## 3. Methods

**Models.** All models are scikit-learn [8] `Pipeline`s with a `StandardScaler` fit on training data
only. Hyperparameters are chosen by validation ROC-AUC (fit on train, score on validation), then
the chosen configuration is refit on train + validation before predicting the test period.

| Model | Grid |
|---|---|
| Logistic Regression | C in {0.001, 0.01, 0.1, 1, 10} |
| Random Forest [10] (300 trees) | max_depth in {3, 5, 8}, min_samples_leaf in {20, 50, 100} |
| SVM [11] (RBF, Platt-scaled probabilities [12]) | C in {0.1, 1, 10}, gamma in {scale, 0.01} |

**Decision threshold (frozen before testing).** A model goes long when its predicted P(up)
exceeds the median predicted probability on its own fit data, so it is in the market on roughly
half of the fit days. With the default 0.5 threshold every model inherits the training period's
58% up rate and predicts "up" on 88-100% of validation days, so the strategy is almost identical to
Buy & Hold (beta 0.88-1.00 on validation; `results/tables/appendix_threshold_0.5/`). That design
cannot tell us anything about timing, so the median threshold was chosen on the validation period
and frozen, together with the model list, grids and features, in commit `760e037` before the test
set was used. The threshold uses only the model's predictions on its own fit data, never
validation or test outcomes.

**Backtest.** Long-or-cash, no leverage or shorting. Daily return = position x open-to-open return,
with `position = signal.shift(2)` so that a signal from the close of day *t* earns
`Open[t+2] / Open[t+1] - 1`. Costs of 5 bps per side are charged on every change in position;
sensitivity is reported at 0, 5, 10 and 20 bps. Every strategy, including the baselines, goes
through the same backtest function.

**Is it just market exposure?** For each strategy we regress its daily net return on the Buy &
Hold return, `r_s = alpha + beta * r_m + e` (Jensen's alpha [13]), with Newey-West (5 lag)
standard errors [14]. Beta measures
how much of the return is market exposure; alpha (annualized) and its t-statistic measure timing
skill net of costs. We also report the information ratio of the return in excess of Buy & Hold,
the average market return on days the strategy was invested vs. in cash (a skilful timer is in on
better-than-average days), and the break-even cost: the per-side cost at which gross alpha would
be used up by turnover. Finally, each model is compared with 100 random long-or-cash strategies
invested on the same share of days; `model_beats_share` is the share of those it beats on Sharpe
ratio [15].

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

All numbers below come from `python scripts/run_all.py --final`, run once with the frozen
configuration. Trading results are net of 5 bps per side unless stated. Full tables are in
`results/tables/`, figures in `results/figures/`.

### 4.1 Classification: near chance

| Model | SPY val AUC | SPY test AUC | SPY test acc. | QQQ val AUC | QQQ test AUC | QQQ test acc. |
|---|---|---|---|---|---|---|
| LR (lags only) | 0.507 | 0.470 | 0.485 | 0.502 | 0.526 | 0.518 |
| LR | 0.502 | 0.470 | 0.461 | 0.506 | 0.511 | 0.525 |
| RF | 0.504 | 0.495 | 0.499 | 0.532 | 0.492 | 0.483 |
| SVM | 0.517 | 0.491 | 0.495 | 0.573 | 0.481 | 0.450 |
| Always-Up | 0.500 | 0.500 | **0.571** | 0.500 | 0.500 | **0.574** |

Every test ROC-AUC lies between 0.47 and 0.53. With about 687 test days, the standard error of an
AUC near 0.5 is roughly 0.022 [16], so none of these differs meaningfully from chance. The best
validation model (SVM on QQQ, AUC 0.573) falls to 0.481 on test, which is what selection noise on
a near-random signal looks like [1]. Every model's accuracy is below that of Always-Up, because the
test period has 57% up days while the models predict "up" only about half the time (confusion
matrices: `confusion_test_*.png`). Nonlinear models (RF, SVM) do not beat the linear ones, and
the full 17-feature set does not beat the five lagged returns.

![Confusion matrices, SPY test](../results/figures/confusion_test_SPY.png)

### 4.2 Trading: is it just market exposure?

Test period 2024-01 to 2026-09, 5 bps per side:

| Strategy | Ticker | Cum. return | Sharpe | Max DD | Trades | Exposure | Beta | Alpha (ann.) | Alpha t | Beats random twin |
|---|---|---|---|---|---|---|---|---|---|---|
| LR (lags only) | SPY | 5.6% | 0.23 | -13.1% | 331 | 49% | 0.53 | -8.2% | -1.81 | 47% |
| LR | SPY | 14.9% | 0.48 | -12.6% | 293 | 51% | 0.58 | -6.0% | -0.90 | 69% |
| RF | SPY | 9.9% | 0.37 | -13.2% | 274 | 51% | 0.48 | -5.7% | -1.02 | 58% |
| SVM | SPY | 23.4% | 0.65 | -16.7% | 260 | 52% | 0.69 | -5.5% | -1.15 | 78% |
| Buy & Hold | SPY | **68.6%** | **1.29** | -19.8% | 1 | 100% | 1.00 | 0 | | |
| MA 20/50 | SPY | 41.2% | 1.21 | **-9.6%** | 11 | 81% | 0.48 | 3.4% | 0.67 | |
| LR (lags only) | QQQ | 21.6% | 0.51 | -19.4% | 198 | 48% | 0.63 | -7.4% | -1.38 | 66% |
| LR | QQQ | 47.5% | 1.05 | -15.9% | 250 | 49% | 0.49 | 3.0% | 0.40 | 91% |
| RF | QQQ | 6.6% | 0.24 | -16.3% | 250 | 47% | 0.42 | -7.4% | -1.17 | 45% |
| SVM | QQQ | 8.9% | 0.33 | -15.4% | 244 | 37% | 0.30 | -3.8% | -0.63 | 62% |
| Buy & Hold | QQQ | **87.7%** | **1.21** | -24.2% | 1 | 100% | 1.00 | 0 | | |
| MA 20/50 | QQQ | 44.1% | 0.95 | -15.6% | 13 | 74% | 0.54 | 0.9% | 0.14 | |

"Beta" and "alpha" come from regressing each strategy's daily net return on the Buy & Hold return
(Newey-West t-statistics). "Beats random twin" is the share of 100 random strategies with the same
exposure that the model beats on Sharpe; 50% means no timing skill.

**Yes: what the ML strategies earn is explained by market exposure.** All eight model strategies
have beta between 0.30 and 0.69 and an alpha whose t-statistic is between -1.81 and +0.40; none is
significantly different from zero, and seven of the eight are negative. Their return is roughly
"beta times the market", minus costs. The single best-looking result, LR on QQQ (Sharpe 1.05, 91%
of random twins beaten, alpha t = 0.40), is still statistically indistinguishable from a random
half-in strategy, and it is one of eight model/ticker combinations, so one such result is
expected by chance.

A second check is the market's average return on days a strategy was invested versus in cash. A
skilful timer is in on the good days. For SPY, the models were in on days that averaged +7.1 to
+10.1 bps and out on days averaging +5.9 to +9.2 bps, compared with +8.1 bps unconditionally: no
consistent difference. Only LR on QQQ shows a gap (in +16.2 bps, out +4.2 bps), which again is a
single, non-significant case.

Because every model is in cash about half the time during a strong bull market, none comes close to
Buy & Hold in cumulative return or Sharpe. Lower drawdowns (-13% vs -20% on SPY) follow from lower
exposure, not from avoiding bad days; the MA 20/50 crossover achieves a better drawdown (-9.6%)
with 11 trades. Results for the 0.5 threshold on the validation period, where the models are almost
always invested, give the same conclusion from the other side: beta 0.88-1.00 and alpha near zero
(`appendix_threshold_0.5/`).

![SPY test equity curves](../results/figures/equity_test_SPY.png)
![QQQ test equity curves](../results/figures/equity_test_QQQ.png)

### 4.3 Transaction-cost sensitivity

Test-period Sharpe at 0 / 5 / 20 bps per side (`cost_sensitivity_test_*.png`):

| Strategy | SPY | QQQ |
|---|---|---|
| LR (lags only) | 0.76 / 0.23 / -1.33 | 0.73 / 0.51 / -0.14 |
| LR | 0.93 / 0.48 / -0.86 | 1.36 / 1.05 / 0.11 |
| RF | 0.83 / 0.37 / -1.00 | 0.58 / 0.24 / -0.77 |
| SVM | 1.02 / 0.65 / -0.43 | 0.72 / 0.33 / -0.84 |
| Buy & Hold | 1.29 / 1.29 / 1.29 | 1.21 / 1.21 / 1.21 |
| MA 20/50 | 1.22 / 1.21 / 1.15 | 0.96 / 0.95 / 0.90 |

The models trade 200-330 times in 2.75 years (one position change every two to three days), so
cost matters a great deal: each 5 bps per side costs them roughly 0.2-0.5 of Sharpe, and at 20 bps
every model strategy except LR on QQQ has a negative Sharpe. Even with zero cost, no model beats
Buy & Hold on SPY, and only LR on QQQ does (1.36 vs 1.21). The break-even cost, the per-side cost
at which gross alpha is used up, is undefined (no positive gross alpha) for six of the eight model
strategies; it is 8.3 bps for LR on QQQ and 0.8 bps for SVM on QQQ. For comparison, the MA
crossover trades so rarely that its Sharpe barely moves between 0 and 20 bps.

![SPY Sharpe vs cost, test](../results/figures/cost_sensitivity_test_SPY.png)
![QQQ Sharpe vs cost, test](../results/figures/cost_sensitivity_test_QQQ.png)

### 4.4 Walk-forward

The yearly expanding-window walk-forward re-tunes and refits every model each year
(`wf_*_folds_*.csv`, `wf_*_auc_*.png`, `wf_*_sharpe_*.png`). Over the stitched periods, at 5 bps:

| Model | SPY 2019-23 Sharpe | SPY 2024-26 Sharpe | QQQ 2019-23 Sharpe | QQQ 2024-26 Sharpe | Mean yearly AUC, 2024-26 (SPY / QQQ) | Alpha t, 2024-26 (SPY / QQQ) |
|---|---|---|---|---|---|---|
| LR (lags only) | 0.51 | 0.12 | 0.66 | 0.21 | 0.465 / 0.522 | -2.76 / -2.27 |
| LR | 0.41 | 0.38 | 0.89 | 0.64 | 0.491 / 0.495 | -1.00 / -0.50 |
| RF | 0.27 | 0.15 | 0.29 | 0.60 | 0.483 / 0.479 | -1.50 / -0.49 |
| SVM | 0.48 | 0.55 | 0.75 | -0.39 | 0.507 / 0.458 | -2.12 / -1.93 |
| Buy & Hold | 0.85 | 1.29 | 0.97 | 1.21 | | |
| MA 20/50 | 0.55 | 1.21 | 0.64 | 0.95 | | |

Results are unstable from year to year: SVM on SPY has a Sharpe of 1.27 in 2024 and 0.06 in 2025,
while RF has 0.41 and 0.61 in those years and -1.17 in 2026, and the ranking of models changes
every year. Across all eight walk-forward years (2019-2026), yearly AUCs range from 0.42 to 0.59 with no model consistently above 0.5. Over
2024-2026 every model's walk-forward alpha is negative, and for LR (lags only) and SVM it is
significantly so (t between -1.9 and -2.8), a sign that frequent re-tuning on noisy one-year
validation windows adds turnover without adding skill. Buy & Hold has the highest Sharpe in every
stitched period for both tickers.

![SPY walk-forward Sharpe by year, 2024-2026](../results/figures/wf_test_sharpe_SPY.png)
![QQQ walk-forward AUC by year, 2024-2026](../results/figures/wf_test_auc_QQQ.png)

## 5. Error Analysis and Discussion

**Why the models fail to rank.** Next-day open-to-open direction of a broad index ETF is close to
unpredictable from its own price and volume history: the features are public, widely used, and
any persistent pattern would be traded away [3]. The RF permutation importances on the test period
are tiny (the largest drop in AUC when a feature is shuffled is under 0.008) and about half are
negative, meaning that shuffling the feature *improves* test AUC (`importance_rf_test_*.png`). The
ranking also changes between periods: on SPY the overnight gap is the most useful feature on
validation and the most harmful one on test. This is a model fitting
noise, consistent with an AUC of 0.5.

![RF permutation importance, SPY test](../results/figures/importance_rf_test_SPY.png)

**Base-rate shift is the main source of classification error.** The median threshold puts the
model in the market about half the time. That is the right design for testing timing skill, but
it guarantees errors in a period with 57% up days: about half of the model's "down" calls are
wrong simply because most days are up. The 0.5 threshold has the opposite problem, inheriting the
58% training base rate and almost never predicting "down". Neither choice adds information; they
only move the strategy along the line between cash and Buy & Hold. This is the clearest way to
see that the returns are a function of exposure, not of prediction.

**Why the validation results did not carry over.** On validation (2022-2023, a period with 50% up
days that includes a bear market), the models looked slightly better than their random twins
(64-95% of twins beaten in the 2019-2023 walk-forward). On the test period the share falls to
45-91%, with a median around 64%, and none of the alphas is significant. Two effects explain most of that. First, beating a random twin with the same exposure is
easier than it looks, because the random twin switches position about 340 times and pays more
cost than the models' 200-330 trades; part of the "edge" is lower turnover rather than skill.
Second, picking the best of several models and grids on a two-year validation window rewards
noise, as the SVM/QQQ drop from 0.573 to 0.481 AUC shows.

**Does nonlinearity help?** No. RF and SVM do not beat LR on AUC, Sharpe or alpha, and the full
feature set does not beat lagged returns alone. The simplest external baseline (MA 20/50, 11-13
trades) has a better Sharpe than every model on SPY and every model but one on QQQ, mainly because
it trades rarely and stays invested in up-trends.

## 6. Limitations and Conclusion

**Limitations.** Two ETFs and one 2.75-year test period, which was a strong bull market; results in
a sideways or falling market could differ, and the walk-forward gives only three test years. Costs
are a flat 5 bps per side with no slippage model or bid-ask variation; we only trade at the open.
Long-or-cash only, so the strategy cannot profit from correctly predicted down days, and cash earns
no interest (risk-free rate 0). Features are limited to the ticker's own price and volume history;
we deliberately did not add more technical indicators, as more indicators of the same kind are
unlikely to change the conclusion and add more chances to overfit. The model and threshold were
chosen on a two-year validation window that may not be representative. With eight model/ticker
combinations, one result that looks good (LR on QQQ) is expected by chance.

**Conclusion.** With a timing-correct label and backtest (signal at the close, trade at the next
open), Logistic Regression, Random Forest and SVM predict next-day direction of SPY and QQQ at
chance level (test AUC 0.47-0.53), and nonlinear models add nothing over a linear model on lagged
returns. The trading returns of the resulting long-or-cash strategies are explained by their market
exposure: beta of 0.3-0.7, alpha statistically indistinguishable from zero and mostly negative,
and no better than random strategies with the same exposure. With 5 bps per side the models trail
Buy & Hold and a 20/50 moving-average crossover on Sharpe and on cumulative return, and the
walk-forward and cost analysis show this is not an artifact of one split or one cost level.

**Takeaways.**

- *Evaluate timing against exposure, not just against Buy & Hold.* A strategy that is out of the
  market half the time will have a lower drawdown and a different return than Buy & Hold whether or
  not it has any skill. The beta/alpha decomposition and exposure-matched random baselines are what
  separate the two, and they are cheap to add to any trading backtest.
- *Turnover is the hidden cost of a noisy classifier.* A near-chance model flips position every two
  to three days; at 5 bps per side that alone removes 0.2-0.5 of Sharpe, and at 20 bps it makes
  almost every model strategy lose money.
- *Validation edges on noisy targets do not survive.* The best validation model (SVM on QQQ, AUC
  0.573) fell to 0.481 on test. Freezing the design before testing, and checking a walk-forward,
  is what prevents such a selection effect from being reported as a result.
- *Model choice is secondary here.* Moving from a linear model on five lagged returns to RF or SVM
  on 17 features did not help. For daily index ETF timing, what decides performance is how much
  of the time a strategy is invested and how often it trades.

**Future work.** The pipeline can test other questions with the same safeguards: information that
is not in the ticker's own price history (e.g. volatility index, rates, cross-asset signals),
longer holding periods where costs matter less, a no-trade band around the threshold to cut
turnover, or a market that is not dominated by one long bull run.

## References

[1] D. H. Bailey, J. M. Borwein, M. López de Prado, and Q. J. Zhu. Pseudo-mathematics and financial
charlatanism: The effects of backtest overfitting on out-of-sample performance. *Notices of the
American Mathematical Society*, 61(5):458-471, 2014.

[2] M. López de Prado. *Advances in Financial Machine Learning*. Wiley, 2018.

[3] E. F. Fama. Efficient capital markets: A review of theory and empirical work. *The Journal of
Finance*, 25(2):383-417, 1970.

[4] A. W. Lo and A. C. MacKinlay. Stock market prices do not follow random walks: Evidence from a
simple specification test. *The Review of Financial Studies*, 1(1):41-66, 1988.

[5] W. Brock, J. Lakonishok, and B. LeBaron. Simple technical trading rules and the stochastic
properties of stock returns. *The Journal of Finance*, 47(5):1731-1764, 1992.

[6] C. Krauss, X. A. Do, and N. Huck. Deep neural networks, gradient-boosted trees, random
forests: Statistical arbitrage on the S&P 500. *European Journal of Operational Research*,
259(2):689-702, 2017.

[7] S. Gu, B. Kelly, and D. Xiu. Empirical asset pricing via machine learning. *The Review of
Financial Studies*, 33(5):2223-2273, 2020.

[8] F. Pedregosa et al. Scikit-learn: Machine learning in Python. *Journal of Machine Learning
Research*, 12:2825-2830, 2011.

[9] J. W. Wilder. *New Concepts in Technical Trading Systems*. Trend Research, 1978.

[10] L. Breiman. Random forests. *Machine Learning*, 45(1):5-32, 2001.

[11] C. Cortes and V. Vapnik. Support-vector networks. *Machine Learning*, 20(3):273-297, 1995.

[12] J. C. Platt. Probabilistic outputs for support vector machines and comparisons to regularized
likelihood methods. In *Advances in Large Margin Classifiers*, pages 61-74. MIT Press, 1999.

[13] M. C. Jensen. The performance of mutual funds in the period 1945-1964. *The Journal of
Finance*, 23(2):389-416, 1968.

[14] W. K. Newey and K. D. West. A simple, positive semi-definite, heteroskedasticity and
autocorrelation consistent covariance matrix. *Econometrica*, 55(3):703-708, 1987.

[15] W. F. Sharpe. Mutual fund performance. *The Journal of Business*, 39(1):119-138, 1966.

[16] J. A. Hanley and B. J. McNeil. The meaning and use of the area under a receiver operating
characteristic (ROC) curve. *Radiology*, 143(1):29-36, 1982.
