"""Long-or-cash backtest shared by all strategies.

Timing convention (see AGENT.md):
- The signal for day t is computed after the close of day t.
- The trade executes at the open of day t+1, and the position is held until the open of day t+2.
- So signal[t] earns open-to-open return Open[t+2] / Open[t+1] - 1.
"""
import pandas as pd


def open_to_open_returns(open_: pd.Series) -> pd.Series:
    """r[t] = Open[t] / Open[t-1] - 1, the return of holding from open t-1 to open t."""
    return open_.pct_change()


def backtest(signal: pd.Series, open_: pd.Series, cost_bps: float = 5) -> pd.Series:
    """Daily strategy returns, indexed by the day the holding period ends.

    signal.shift(2) aligns signal[t] with r[t+2] = Open[t+2] / Open[t+1] - 1.
    Costs are charged on each change in position.
    """
    ret = open_to_open_returns(open_)
    pos = signal.shift(2).fillna(0)
    turnover = pos.diff().abs().fillna(pos.abs())
    return pos * ret - turnover * cost_bps / 1e4
