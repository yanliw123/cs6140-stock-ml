"""Feature engineering and label construction.

Rule: the feature row for day t may only use information available at the close of day t.
"""
import pandas as pd


def rsi(close: pd.Series, window: int = 14) -> pd.Series:
    """Wilder-smoothed RSI."""
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    return 100 - 100 / (1 + gain / loss)


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    """Lagged returns, MA deviation, MA20>MA50 flag, RSI(14), rolling volatility, volume ratio.

    Every column is a ratio or return computed with backward-looking windows only.
    """
    close, open_, vol = df["Close"], df["Open"], df["Volume"]
    ret = close.pct_change()
    f = pd.DataFrame(index=df.index)
    for k in (1, 2, 3, 5, 10):
        f[f"ret_{k}"] = close.pct_change(k)
    f["gap"] = open_ / close.shift(1) - 1          # overnight move into day t
    f["intraday"] = close / open_ - 1              # open-to-close move on day t
    for w in (5, 10, 20, 50):
        f[f"ma_dev_{w}"] = close / close.rolling(w).mean() - 1
    f["ma20_gt_ma50"] = (close.rolling(20).mean() > close.rolling(50).mean()).astype(float)
    f["rsi_14"] = rsi(close, 14)
    f["vol_10"] = ret.rolling(10).std()
    f["vol_20"] = ret.rolling(20).std()
    f["range"] = (df["High"] - df["Low"]) / close
    f["volume_ratio"] = vol / vol.rolling(20).mean()
    return f


def make_label(df: pd.DataFrame) -> pd.Series:
    """Label aligned with the trade we can actually make.

    The signal is known after the close of day t, so the earliest trade is the open of day t+1.
    y_t = 1 if Open[t+2] > Open[t+1] else 0. The last two rows have no label and must be dropped.
    """
    open_ = df["Open"]
    future = open_.shift(-2) / open_.shift(-1) - 1
    return (future > 0).astype("Int64").where(future.notna())


def build_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Features + label `y`, with warm-up rows and unlabeled tail rows dropped."""
    data = make_features(df)
    data["y"] = make_label(df)
    return data.dropna().astype({"y": int})
