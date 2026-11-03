"""Download, cache, and sanity-check daily price data from Yahoo Finance."""
from pathlib import Path

import pandas as pd

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"


def download(ticker: str, start: str, end: str) -> pd.DataFrame:
    """Download adjusted daily OHLCV for one ticker and save it to data/raw/<ticker>.csv."""
    raise NotImplementedError


def load_raw(ticker: str) -> pd.DataFrame:
    """Load the cached CSV for a ticker (indexed by date)."""
    raise NotImplementedError


def check_data(df: pd.DataFrame) -> dict:
    """Return row count, date range, missing values, duplicate dates, zero-volume days."""
    raise NotImplementedError
