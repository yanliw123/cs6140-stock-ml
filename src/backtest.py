"""Long-or-cash backtest shared by all strategies."""
import pandas as pd


def backtest(signal: pd.Series, close: pd.Series, cost_bps: float = 5) -> pd.Series:
    """Daily strategy returns.

    Signal on day t sets the position for day t+1 (shift by one day), and costs are
    charged on each change in position.
    """
    ret = close.pct_change()
    pos = signal.shift(1).fillna(0)
    turnover = pos.diff().abs().fillna(0)
    return pos * ret - turnover * cost_bps / 1e4
