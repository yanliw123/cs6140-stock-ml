"""Feature engineering and label construction.

Rule: the feature row for day t may only use information available at the close of day t.
"""
import pandas as pd


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    """Lagged returns, MA deviation, MA20>MA50 flag, RSI(14), rolling volatility, volume ratio."""
    raise NotImplementedError


def make_label(df: pd.DataFrame) -> pd.Series:
    """y_t = 1 if Close_{t+1} > Close_t else 0. The last row has no label and must be dropped."""
    raise NotImplementedError


def rsi(close: pd.Series, window: int = 14) -> pd.Series:
    """Wilder-smoothed RSI."""
    raise NotImplementedError
