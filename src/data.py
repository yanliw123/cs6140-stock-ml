"""Download, cache, and sanity-check daily price data from Yahoo Finance."""
from pathlib import Path

import pandas as pd

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"
COLUMNS = ["Open", "High", "Low", "Close", "Volume"]


def download(ticker: str, start: str, end: str) -> pd.DataFrame:
    """Download adjusted daily OHLCV for one ticker and save it to data/raw/<ticker>.csv.

    auto_adjust=True adjusts Open/High/Low/Close for splits and dividends, so open-to-open
    returns are total returns.
    """
    import yfinance as yf

    df = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[COLUMNS].sort_index()
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df.index.name = "Date"
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(RAW_DIR / f"{ticker}.csv")
    return df


def load_raw(ticker: str) -> pd.DataFrame:
    """Load the cached CSV for a ticker (indexed by date, ascending)."""
    df = pd.read_csv(RAW_DIR / f"{ticker}.csv", index_col="Date", parse_dates=True)
    return df[COLUMNS].sort_index()


def check_data(df: pd.DataFrame) -> dict:
    """Return row count, date range, missing values, duplicate dates, zero-volume days."""
    prices = df[["Open", "High", "Low", "Close"]]
    return {
        "rows": len(df),
        "start": df.index.min().date().isoformat(),
        "end": df.index.max().date().isoformat(),
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_dates": int(df.index.duplicated().sum()),
        "zero_volume_days": int((df["Volume"] == 0).sum()),
        "nonpositive_prices": int((prices <= 0).sum().sum()),
        "high_below_low": int((df["High"] < df["Low"]).sum()),
        "max_calendar_gap_days": int(df.index.to_series().diff().dt.days.max()),
    }
