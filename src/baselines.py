"""External baselines: Buy & Hold, Moving Average Crossover, exposure-matched, Always-Up classifier."""
import numpy as np
import pandas as pd


def buy_and_hold_signal(close: pd.Series) -> pd.Series:
    return pd.Series(1, index=close.index)


def ma_crossover_signal(close: pd.Series, fast: int = 20, slow: int = 50) -> pd.Series:
    """1 when the fast MA is above the slow MA at the close of day t, else 0."""
    return (close.rolling(fast).mean() > close.rolling(slow).mean()).astype(int)


def exposure_matched_signal(index, exposure: float, seed: int = 42) -> pd.Series:
    """Random long-or-cash signal invested on the same share of days as a model.

    Answers: does the model beat simply being in the market `exposure` of the time?
    Run with several seeds and report the mean and spread.
    """
    rng = np.random.default_rng(seed)
    return pd.Series((rng.random(len(index)) < exposure).astype(int), index=index)


def always_up_prediction(index) -> pd.Series:
    """Majority-class baseline for classification metrics."""
    return pd.Series(1, index=index)
