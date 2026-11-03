"""Feature engineering and label construction.

Rule: the feature row for day t may only use information available at the close of day t.
"""
import pandas as pd


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    """Lagged returns, MA deviation, MA20>MA50 flag, RSI(14), rolling volatility, volume ratio."""
    raise NotImplementedError


def make_label(df: pd.DataFrame) -> pd.Series:
    """Label aligned with the trade we can actually make.

    The signal is known after the close of day t, so the earliest trade is the open of day t+1.
    y_t = 1 if Open[t+2] > Open[t+1] else 0. The last two rows have no label and must be dropped.
    """
    open_ = df["Open"]
    future = open_.shift(-2) / open_.shift(-1) - 1
    return (future > 0).astype("Int64").where(future.notna())


def rsi(close: pd.Series, window: int = 14) -> pd.Series:
    """Wilder-smoothed RSI."""
    raise NotImplementedError
