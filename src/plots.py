"""Figures for the report: equity curves, confusion matrices, feature importance, cost sensitivity."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

# One color per strategy in every figure (tab10).
COLORS = {"LR (lags only)": "#1f77b4", "LR": "#ff7f0e", "RF": "#2ca02c", "SVM": "#d62728",
          "Buy & Hold": "#9467bd", "MA 20/50": "#8c564b"}


def equity_curves(returns: dict[str, pd.Series], title: str, path) -> None:
    """Plot growth of $1 for each strategy's daily return series."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name, r in returns.items():
        ax.plot((1 + r.fillna(0)).cumprod(), label=name, linewidth=1.4, color=COLORS.get(name))
    ax.set_title(title)
    ax.set_ylabel("Growth of $1")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def cost_sensitivity(trade: pd.DataFrame, strategies: list[str], title: str, path) -> None:
    """Annualized Sharpe of each strategy as the per-side transaction cost rises."""
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for name in strategies:
        d = trade[trade.strategy == name].sort_values("cost_bps")
        ax.plot(d["cost_bps"], d["sharpe"], marker="o", label=name, linewidth=1.4,
                color=COLORS.get(name))
    ax.axhline(0, color="grey", linewidth=0.8)
    ax.set_xlabel("Cost per side (bps)")
    ax.set_ylabel("Annualized Sharpe")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def confusion_matrices(cms: dict, title: str, path) -> None:
    """One 2x2 confusion matrix per model (rows = actual, columns = predicted; 0 = down, 1 = up)."""
    import numpy as np
    n = len(cms)
    fig, axes = plt.subplots(1, n, figsize=(3.2 * n, 3.2))
    axes = np.atleast_1d(axes)
    for ax, (name, cm) in zip(axes, cms.items()):
        ax.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=11)
        ax.set_xticks([0, 1], ["down", "up"])
        ax.set_yticks([0, 1], ["down", "up"])
        ax.set_xlabel("Predicted")
        ax.set_title(name, fontsize=10)
    axes[0].set_ylabel("Actual")
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def feature_importance(importance: pd.Series, title: str, path) -> None:
    """Horizontal bar chart of permutation importance (drop in ROC-AUC when a feature is shuffled)."""
    imp = importance.sort_values()
    fig, ax = plt.subplots(figsize=(6, 0.28 * len(imp) + 1.2))
    ax.barh(imp.index, imp.values, color="#4C78A8")
    ax.axvline(0, color="grey", linewidth=0.8)
    ax.set_xlabel("Mean drop in ROC-AUC when shuffled")
    ax.set_title(title, fontsize=10)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def walk_forward_bars(folds: pd.DataFrame, metric: str, title: str, path) -> None:
    """Grouped bars of one metric per walk-forward year, one bar per strategy."""
    order = list(dict.fromkeys(folds["strategy"]))
    wide = folds.pivot(index="year", columns="strategy", values=metric)[order]
    fig, ax = plt.subplots(figsize=(7, 4))
    wide.plot.bar(ax=ax, width=0.8, rot=0, color=[COLORS.get(c, "grey") for c in order])
    ax.axhline(0 if metric != "roc_auc" else 0.5, color="grey", linewidth=0.8)
    ax.set_xlabel("Test year")
    ax.set_ylabel(metric)
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
