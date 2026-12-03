"""Exposure decomposition and walk-forward fold boundaries."""
import numpy as np
import pandas as pd

from src.analysis import exposure_report, ols_alpha_beta


def _market(n=500, seed=1):
    rng = np.random.default_rng(seed)
    return pd.Series(rng.normal(0.0004, 0.01, n), index=pd.bdate_range("2020-01-01", periods=n))


def test_buy_and_hold_has_beta_one_alpha_zero():
    m = _market()
    reg = ols_alpha_beta(m, m)
    assert abs(reg["beta"] - 1) < 1e-10 and abs(reg["alpha_daily"]) < 1e-12


def test_half_exposure_random_timer_has_beta_about_half_and_no_alpha():
    m = _market(5000)
    pos = pd.Series(np.random.default_rng(2).integers(0, 2, len(m)), index=m.index)
    rep = exposure_report(pos * m, pos * m, m, pos)
    assert abs(rep["beta"] - 0.5) < 0.05
    assert abs(rep["alpha_t"]) < 3


def test_perfect_timer_has_positive_alpha_and_breakeven():
    m = _market(1000)
    pos = (m > 0).astype(int)
    rep = exposure_report(pos * m, pos * m, m, pos)
    assert rep["alpha_ann"] > 0 and rep["breakeven_cost_bps"] > 0
    assert rep["mkt_ret_in_bps"] > 0 > rep["mkt_ret_out_bps"]


def test_walk_forward_never_fits_on_test_year():
    from sklearn.dummy import DummyClassifier
    from src.walkforward import walk_forward_signals

    seen = []

    class Spy(DummyClassifier):
        def fit(self, X, y):
            seen.append(X.index.max())
            return super().fit(X, y)

    idx = pd.bdate_range("2016-01-01", "2020-12-31")
    rng = np.random.default_rng(0)
    data = pd.DataFrame({"x": rng.normal(size=len(idx)),
                         "y": rng.integers(0, 2, len(idx))}, index=idx)
    _, sig, info = walk_forward_signals(data, Spy(strategy="prior"), {"strategy": ["prior"]},
                                        ["x"], [2019, 2020], lambda m, X: 0.5)
    # fits: (inner tune, refit) per year; every fit ends before the year being predicted
    assert seen[1] < pd.Timestamp("2019-01-01") and seen[3] < pd.Timestamp("2020-01-01")
    assert seen[0] < pd.Timestamp("2018-01-01")
    assert sig.index.min().year == 2019 and sig.index.max().year == 2020
