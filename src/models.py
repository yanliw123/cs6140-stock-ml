"""Model pipelines and hyperparameter grids. Every model is wrapped with StandardScaler."""
import warnings

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# SVC(probability=True) (Platt scaling) is deprecated from scikit-learn 1.9 but still works; we
# only need its scores for ROC-AUC and a threshold, so keep it and pin scikit-learn < 1.11.
warnings.filterwarnings("ignore", message=".*probability.*parameter was deprecated", category=FutureWarning)


def get_models(random_state: int = 42) -> dict:
    """Return {name: (sklearn Pipeline, param_grid)} for 'logreg', 'rf', 'svm'."""
    return {
        "logreg": (
            Pipeline([("scaler", StandardScaler()),
                      ("clf", LogisticRegression(max_iter=2000, random_state=random_state))]),
            {"clf__C": [0.001, 0.01, 0.1, 1.0, 10.0]},
        ),
        "rf": (
            Pipeline([("scaler", StandardScaler()),
                      ("clf", RandomForestClassifier(n_estimators=300, n_jobs=-1,
                                                     random_state=random_state))]),
            {"clf__max_depth": [3, 5, 8], "clf__min_samples_leaf": [20, 50, 100]},
        ),
        "svm": (
            Pipeline([("scaler", StandardScaler()),
                      ("clf", SVC(kernel="rbf", probability=True, random_state=random_state))]),
            {"clf__C": [0.1, 1.0, 10.0], "clf__gamma": ["scale", 0.01]},
        ),
    }
