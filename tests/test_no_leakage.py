"""Leakage checks.

- Changing a future price must not change any earlier feature row.
- A signal computed at the close of day t can only earn returns from the open of day t+1 onward.
"""
import pandas as pd

from src.backtest import backtest
from src.features import make_label


def test_signal_trades_next_open():
    open_ = pd.Series([100.0, 110.0, 99.0, 108.9, 100.0])
    signal = pd.Series([1, 0, 0, 0, 0])
    strat = backtest(signal, open_, cost_bps=0)
    # Signal at close of day 0 buys at open of day 1 and sells at open of day 2: 99 / 110 - 1 = -10%.
    # It must NOT earn the day 0 -> day 1 move (+10%).
    assert abs(strat.iloc[1]) < 1e-12
    assert abs(strat.iloc[2] - (-0.1)) < 1e-12
    assert abs(strat.drop(index=2)).max() < 1e-12


def test_label_matches_trade():
    df = pd.DataFrame({"Open": [100.0, 110.0, 99.0, 108.9, 100.0]})
    y = make_label(df)
    assert list(y.iloc[:3]) == [0, 1, 0]  # 99<110, 108.9>99, 100<108.9
    assert y.iloc[-2:].isna().all()


def _synthetic(n=200, seed=0):
    import numpy as np
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    open_ = close * (1 + rng.normal(0, 0.003, n))
    idx = pd.bdate_range("2020-01-01", periods=n)
    return pd.DataFrame({"Open": open_, "High": np.maximum(open_, close) * 1.002,
                         "Low": np.minimum(open_, close) * 0.998, "Close": close,
                         "Volume": rng.integers(1e6, 2e6, n).astype(float)}, index=idx)


def test_features_do_not_use_future():
    from src.features import make_features
    df = _synthetic()
    base = make_features(df)
    t = 120
    bumped = df.copy()
    bumped.iloc[t + 1:, :] *= 1.5  # change every price after day t
    after = make_features(bumped)
    pd.testing.assert_frame_equal(base.iloc[: t + 1], after.iloc[: t + 1])


def test_split_is_chronological_and_purged():
    from src.features import build_dataset
    from src.split import chronological_split
    data = build_dataset(_synthetic(400))
    tr, va, te = chronological_split(data, "2020-09-30", "2020-12-31")
    assert tr.index.max() < va.index.min() and va.index.max() < te.index.min()
    # the purged rows' labels would use opens inside the next set
    first_val = data.loc["2020-10-01":].index[0]
    assert (data.index > tr.index.max()).sum() - (data.index >= first_val).sum() == 2
