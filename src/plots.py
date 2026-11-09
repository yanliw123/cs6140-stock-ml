"""Figures for the report: equity curves, confusion matrices, feature importance, cost sensitivity."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def equity_curves(returns: dict[str, pd.Series], title: str, path) -> None:
    """Plot growth of $1 for each strategy's daily return series."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name, r in returns.items():
        ax.plot((1 + r.fillna(0)).cumprod(), label=name, linewidth=1.4)
    ax.set_title(title)
    ax.set_ylabel("Growth of $1")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
