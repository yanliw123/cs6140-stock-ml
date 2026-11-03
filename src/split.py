"""Chronological train / validation / test split (never shuffle)."""
import pandas as pd


def chronological_split(df: pd.DataFrame, train_end: str, val_end: str):
    """Return (train, val, test) DataFrames split by date."""
    raise NotImplementedError
