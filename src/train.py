"""Tune each model on the validation set, refit on train+val, predict on test."""
from sklearn.base import clone
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import ParameterGrid


def tune_on_validation(pipeline, param_grid, X_train, y_train, X_val, y_val, scoring="roc_auc"):
    """Fit on train, score on val for each param set, return best params, score, and all results."""
    if scoring != "roc_auc":
        raise ValueError("only roc_auc is supported")
    results = []
    for params in ParameterGrid(param_grid):
        model = clone(pipeline).set_params(**params).fit(X_train, y_train)
        score = roc_auc_score(y_val, model.predict_proba(X_val)[:, 1])
        results.append((params, score))
    best_params, best_score = max(results, key=lambda r: r[1])
    return best_params, best_score, results


def fit_final(pipeline, best_params, X_trainval, y_trainval):
    """Refit the chosen configuration on train+val."""
    return clone(pipeline).set_params(**best_params).fit(X_trainval, y_trainval)
