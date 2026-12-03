"""Is a strategy's return just market exposure? Beta/alpha decomposition and cost break-even.

All inputs are daily return series from `src.backtest.backtest`, indexed by the day the holding
period ends, so the market series is the Buy & Hold (open-to-open) return over the same days.
"""
import numpy as np
import pandas as pd


def ols_alpha_beta(strategy: pd.Series, market: pd.Series, lags: int = 5) -> dict:
    """Regress strategy on market returns: r_s = a + b * r_m + e.

    Standard errors are Newey-West (HAC) with `lags` lags, since daily residuals of a
    strategy that switches in and out of the market are autocorrelated and heteroskedastic.
    """
    df = pd.concat([strategy, market], axis=1, keys=["s", "m"]).dropna()
    y, x = df["s"].to_numpy(), df["m"].to_numpy()
    X = np.column_stack([np.ones_like(x), x])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ coef
    n = len(y)
    xtx_inv = np.linalg.inv(X.T @ X)
    u = X * resid[:, None]
    s = u.T @ u
    for lag in range(1, lags + 1):
        w = 1 - lag / (lags + 1)
        g = u[lag:].T @ u[:-lag]
        s += w * (g + g.T)
    cov = xtx_inv @ s @ xtx_inv
    se = np.sqrt(np.maximum(np.diag(cov), 0))
    # A strategy identical to the market has zero residuals: alpha is exactly 0, t is undefined.
    if np.allclose(resid, 0, atol=1e-12):
        se = np.array([np.nan, np.nan])
    ss_tot = ((y - y.mean()) ** 2).sum()
    return {"alpha_daily": coef[0], "beta": coef[1], "alpha_t": coef[0] / se[0],
            "beta_t": coef[1] / se[1],
            "r2": 1 - (resid ** 2).sum() / ss_tot if ss_tot > 0 else np.nan, "n_days": n}


def exposure_report(strategy_gross: pd.Series, strategy_net: pd.Series, market: pd.Series,
                    position: pd.Series, annualization: int = 252) -> dict:
    """How much of a strategy's return is explained by being long the market.

    - beta / alpha (annualized, net of costs) from `ols_alpha_beta`
    - information ratio of the strategy's return in excess of Buy & Hold
    - mean market return on days the strategy was invested vs in cash: a skilful timer is in
      the market on better-than-average days and out on worse-than-average days
    - break-even cost: the per-side cost (bps) at which gross alpha would be eaten by costs
    """
    reg = ols_alpha_beta(strategy_net, market)
    active = (strategy_net - market).dropna()
    ir = np.sqrt(annualization) * active.mean() / active.std() if active.std() > 0 else np.nan
    pos = position.reindex(market.index).fillna(0)
    m_in, m_out = market[pos == 1], market[pos == 0]
    gross = ols_alpha_beta(strategy_gross, market)
    turnover = pos.diff().abs().fillna(pos.abs()).mean()
    # Only defined when there is positive gross alpha to lose; otherwise no cost level helps.
    breakeven = (gross["alpha_daily"] / turnover * 1e4
                 if turnover > 0 and gross["alpha_daily"] > 0 else np.nan)
    return {
        "beta": reg["beta"], "alpha_ann": reg["alpha_daily"] * annualization,
        "alpha_t": reg["alpha_t"], "r2": reg["r2"],
        "info_ratio_vs_bh": ir,
        "mkt_ret_in_bps": m_in.mean() * 1e4 if len(m_in) else np.nan,
        "mkt_ret_out_bps": m_out.mean() * 1e4 if len(m_out) else np.nan,
        "days_in": int(len(m_in)), "days_out": int(len(m_out)),
        "gross_alpha_ann": gross["alpha_daily"] * annualization,
        "breakeven_cost_bps": breakeven,
    }
