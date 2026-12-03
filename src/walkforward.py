"""Expanding-window walk-forward evaluation, one fold per calendar year.

For test year Y:
- tune hyperparameters by fitting on everything before Y-1 and scoring ROC-AUC on year Y-1
- refit the chosen configuration on everything before Y
- predict year Y
Each training block is purged of its last LABEL_HORIZON rows, whose labels use opens in the next
block. No information from year Y or later is used for year Y.
"""
import pandas as pd

from src.split import LABEL_HORIZON
from src.train import fit_final, tune_on_validation


def _before(df: pd.DataFrame, year: int) -> pd.DataFrame:
    block = df.loc[df.index < pd.Timestamp(f"{year}-01-01")]
    return block.iloc[:-LABEL_HORIZON]


def walk_forward_signals(data: pd.DataFrame, pipe, grid, cols: list[str], years: list[int],
                         threshold_fn) -> tuple[pd.Series, pd.Series, list[dict]]:
    """Out-of-sample probabilities and signals stitched across folds, plus per-fold info.

    threshold_fn(model, X_fit) -> float picks the decision threshold from the fit data only.
    """
    probas, signals, info = [], [], []
    for year in years:
        inner_train = _before(data, year - 1)
        inner_val = _before(data, year).loc[str(year - 1)]
        best, score, _ = tune_on_validation(pipe, grid, inner_train[cols], inner_train["y"],
                                            inner_val[cols], inner_val["y"])
        fit = _before(data, year)
        model = fit_final(pipe, best, fit[cols], fit["y"])
        test = data.loc[str(year)]
        if test.empty:
            continue
        thr = threshold_fn(model, fit[cols])
        p = pd.Series(model.predict_proba(test[cols])[:, 1], index=test.index)
        probas.append(p)
        signals.append((p > thr).astype(int))
        info.append({"year": year, "best_params": str(best), "inner_val_auc": score,
                     "threshold": thr, "train_rows": len(fit), "test_rows": len(test)})
    return pd.concat(probas), pd.concat(signals), info
