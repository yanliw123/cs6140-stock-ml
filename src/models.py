"""Model pipelines and hyperparameter grids. Every model is wrapped with StandardScaler."""


def get_models(random_state: int = 42) -> dict:
    """Return {name: (sklearn Pipeline, param_grid)} for 'logreg', 'rf', 'svm'."""
    raise NotImplementedError
