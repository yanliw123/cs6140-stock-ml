"""Chronological train / validation / test split (never shuffle)."""
import pandas as pd

LABEL_HORIZON = 2  # y_t uses Open[t+2], so the last 2 rows before a boundary see the next set


def chronological_split(df: pd.DataFrame, train_end: str, val_end: str, purge: int = LABEL_HORIZON):
    """Return (train, val, test) DataFrames split by date.

    The last `purge` rows of train and of val are dropped because their labels depend on
    opens that fall inside the next set.
    """
    train = df.loc[:train_end]
    val = df.loc[pd.Timestamp(train_end) + pd.Timedelta(days=1):val_end]
    test = df.loc[pd.Timestamp(val_end) + pd.Timedelta(days=1):]
    if purge:
        train, val = train.iloc[:-purge], val.iloc[:-purge]
    return train, val, test
