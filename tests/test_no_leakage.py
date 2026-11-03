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
