"""Tune each model on the validation set, refit on train+val, predict on test."""


def tune_on_validation(pipeline, param_grid, X_train, y_train, X_val, y_val, scoring="roc_auc"):
    """Fit on train, score on val for each param set, return best params and score."""
    raise NotImplementedError


def fit_final(pipeline, best_params, X_trainval, y_trainval):
    """Refit the chosen configuration on train+val."""
    raise NotImplementedError
