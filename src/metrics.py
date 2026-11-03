"""Classification and trading metrics."""
import pandas as pd


def classification_metrics(y_true, y_pred, y_score=None) -> dict:
    """Accuracy, precision, recall (positive class = up), ROC-AUC, share of predicted ups."""
    raise NotImplementedError


def trading_metrics(strategy_returns: pd.Series, annualization: int = 252, rf: float = 0.0) -> dict:
    """Cumulative return, annualized return, annualized Sharpe, max drawdown, trade count."""
    raise NotImplementedError
