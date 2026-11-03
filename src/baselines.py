"""External baselines: Buy & Hold, Moving Average Crossover, Always-Up classifier."""
import pandas as pd


def buy_and_hold_signal(close: pd.Series) -> pd.Series:
    return pd.Series(1, index=close.index)


def ma_crossover_signal(close: pd.Series, fast: int = 20, slow: int = 50) -> pd.Series:
    """1 when the fast MA is above the slow MA, else 0."""
    raise NotImplementedError


def always_up_prediction(index) -> pd.Series:
    """Majority-class baseline for classification metrics."""
    return pd.Series(1, index=index)
