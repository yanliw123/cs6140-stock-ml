"""Classification and trading metrics."""
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score


def classification_metrics(y_true, y_pred, y_score=None) -> dict:
    """Accuracy, precision, recall (positive class = up), ROC-AUC, share of predicted ups."""
    out = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_score) if y_score is not None else np.nan,
        "share_pred_up": float(np.mean(y_pred)),
    }
    return out


def trading_metrics(strategy_returns: pd.Series, position: pd.Series | None = None,
                    annualization: int = 252, rf: float = 0.0) -> dict:
    """Cumulative return, annualized return, annualized Sharpe, max drawdown, trade count."""
    r = strategy_returns.dropna()
    equity = (1 + r).cumprod()
    n = len(r)
    excess = r - rf / annualization
    sharpe = np.sqrt(annualization) * excess.mean() / excess.std() if excess.std() > 0 else 0.0
    out = {
        "cum_return": equity.iloc[-1] - 1,
        "ann_return": equity.iloc[-1] ** (annualization / n) - 1,
        "sharpe": sharpe,
        "max_drawdown": (equity / equity.cummax() - 1).min(),
    }
    if position is not None:
        out["n_trades"] = int(position.diff().abs().fillna(position.abs()).sum())
        out["exposure"] = float(position.mean())
    return out
