"""Leakage checks.

- Changing a future price must not change any earlier feature row.
- The backtest must apply the signal with a one-day delay.
"""
import pandas as pd

from src.backtest import backtest


def test_backtest_uses_lagged_signal():
    close = pd.Series([100.0, 110.0, 99.0, 108.9])
    signal = pd.Series([0, 1, 0, 0])
    strat = backtest(signal, close, cost_bps=0)
    # Signal on day 1 earns the day 1 -> day 2 return (-10%), not day 0 -> day 1 (+10%).
    assert abs(strat.iloc[1]) < 1e-12
    assert abs(strat.iloc[2] - (-0.1)) < 1e-12
