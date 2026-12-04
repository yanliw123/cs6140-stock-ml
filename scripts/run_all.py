"""End-to-end pipeline: data -> features -> split -> train -> backtest -> results/.

    python scripts/run_all.py --download   # fetch data/raw/*.csv from Yahoo Finance
    python scripts/run_all.py              # pilot: tune on train, evaluate on validation only,
                                           # walk-forward over 2019..val_end year
    python scripts/run_all.py --final      # refit on train+val, evaluate on test (run once),
                                           # walk-forward over the test years
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.inspection import permutation_importance
from sklearn.metrics import confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.analysis import exposure_report  # noqa: E402
from src.backtest import backtest  # noqa: E402
from src.baselines import (always_up_prediction, buy_and_hold_signal,  # noqa: E402
                           exposure_matched_signal, ma_crossover_signal)
from src.data import check_data, download, load_raw  # noqa: E402
from src.features import build_dataset  # noqa: E402
from src.metrics import classification_metrics, trading_metrics  # noqa: E402
from src.models import get_models  # noqa: E402
from src.plots import (confusion_matrices, cost_sensitivity, equity_curves,  # noqa: E402
                       feature_importance, walk_forward_bars)
from src.split import chronological_split  # noqa: E402
from src.train import fit_final, tune_on_validation  # noqa: E402
from src.walkforward import walk_forward_signals  # noqa: E402

TABLES, FIGURES = ROOT / "results" / "tables", ROOT / "results" / "figures"
LAG_FEATURES = ["ret_1", "ret_2", "ret_3", "ret_5", "ret_10"]  # "simple history" feature set
N_RANDOM_SEEDS = 100
MODEL_SPECS = {"lr_lags": ("LR (lags only)", "logreg", "lags"), "lr": ("LR", "logreg", "all"),
               "rf": ("RF", "rf", "all"), "svm": ("SVM", "svm", "all")}
BASELINES = ("Buy & Hold", "MA 20/50")


def model_specs(cfg: dict, feats: list[str]) -> dict:
    """{label: (grid key, feature columns)} for the models listed in config."""
    out = {}
    for key in cfg["models"]:
        label, grid_key, cols = MODEL_SPECS[key]
        out[label] = (grid_key, LAG_FEATURES if cols == "lags" else feats)
    return out


def threshold_fn(cfg: dict):
    """Decision threshold chosen from the fit data only (see config.yaml)."""
    thr = cfg["backtest"]["signal_threshold"]
    if thr == "train_median":
        return lambda model, X_fit: float(np.median(model.predict_proba(X_fit)[:, 1]))
    return lambda model, X_fit: float(thr)


def run_bt(sig: pd.Series, open_: pd.Series, cost: float) -> tuple[pd.Series, pd.Series]:
    """Strategy returns and position, without the two warm-up days of the backtest."""
    return backtest(sig, open_, cost).iloc[2:], sig.shift(2).fillna(0).iloc[2:]


def evaluate_strategies(signals: dict, open_: pd.Series, cfg: dict, seed: int) -> pd.DataFrame:
    """Trading metrics for each signal plus exposure-matched random baselines, at each cost."""
    bt = cfg["backtest"]
    rows = []
    for cost in bt["cost_sensitivity_bps"]:
        model_sharpe = {}
        for name, sig in signals.items():
            r, pos = run_bt(sig, open_, cost)
            m = trading_metrics(r, pos, bt["annualization"], bt["risk_free_rate"])
            model_sharpe[name] = m["sharpe"]
            rows.append({"strategy": name, "cost_bps": cost, **m})
        for name, sig in signals.items():
            if name in BASELINES:
                continue
            exposure = sig.mean()
            sims = []
            for s in range(N_RANDOM_SEEDS):
                r, pos = run_bt(exposure_matched_signal(sig.index, exposure, seed + s), open_, cost)
                sims.append(trading_metrics(r, pos, bt["annualization"], bt["risk_free_rate"]))
            sims = pd.DataFrame(sims)
            row = {"strategy": f"Random @ {name} exposure", "cost_bps": cost, **sims.mean().to_dict()}
            row["sharpe_std"] = sims["sharpe"].std()
            row["cum_return_std"] = sims["cum_return"].std()
            # share of random twins whose Sharpe is below the model's: ~0.5 means no timing skill
            row["model_beats_share"] = float((sims["sharpe"] < model_sharpe[name]).mean())
            rows.append(row)
    trade = pd.DataFrame(rows)
    return trade


def exposure_table(signals: dict, open_: pd.Series, cfg: dict) -> pd.DataFrame:
    """Beta, alpha, information ratio vs Buy & Hold, and in/out-of-market returns per strategy."""
    cost, ann = cfg["backtest"]["cost_bps"], cfg["backtest"]["annualization"]
    market, _ = run_bt(signals["Buy & Hold"], open_, 0)
    rows = []
    for name, sig in signals.items():
        gross, pos = run_bt(sig, open_, 0)
        net, _ = run_bt(sig, open_, cost)
        rows.append({"strategy": name, "cost_bps": cost,
                     **exposure_report(gross, net, market, pos, ann)})
    return pd.DataFrame(rows)


def run_ticker(ticker: str, cfg: dict, final: bool) -> None:
    raw = load_raw(ticker)
    data = build_dataset(raw)
    train, val, test = chronological_split(data, cfg["split"]["train_end"], cfg["split"]["val_end"])
    seed = cfg["random_state"]
    pick_thr = threshold_fn(cfg)
    feats = [c for c in data.columns if c != "y"]
    eval_set = test if final else val
    tag = "test" if final else "val"

    grids = get_models(seed)
    clf_rows, tune_rows, signals, cms, models = [], [], {}, {}, {}
    for label, (key, cols) in model_specs(cfg, feats).items():
        pipe, grid = grids[key]
        best, score, allres = tune_on_validation(pipe, grid, train[cols], train["y"],
                                                 val[cols], val["y"])
        tune_rows += [{"model": label, "params": str(p), "val_auc": s} for p, s in allres]
        fit_data = pd.concat([train, val]) if final else train
        model = fit_final(pipe, best, fit_data[cols], fit_data["y"])
        thr = pick_thr(model, fit_data[cols])
        proba = model.predict_proba(eval_set[cols])[:, 1]
        pred = (proba > thr).astype(int)
        clf_rows.append({"model": label, "best_params": str(best), "threshold": thr,
                         **classification_metrics(eval_set["y"], pred, proba)})
        signals[label] = pd.Series(pred, index=eval_set.index)
        cms[label] = confusion_matrix(eval_set["y"], pred, labels=[0, 1])
        models[label] = (model, cols)
    up = always_up_prediction(eval_set.index)
    clf_rows.append({"model": "Always-Up", "best_params": "", "threshold": np.nan,
                     **classification_metrics(eval_set["y"], up, np.full(len(up), 0.5))})

    close = raw["Close"]
    signals["Buy & Hold"] = buy_and_hold_signal(close).loc[eval_set.index]
    signals["MA 20/50"] = ma_crossover_signal(close).loc[eval_set.index]
    open_ = raw["Open"].loc[eval_set.index]
    trade = evaluate_strategies(signals, open_, cfg, seed)
    expo = exposure_table(signals, open_, cfg)

    pd.DataFrame(clf_rows).to_csv(TABLES / f"classification_{tag}_{ticker}.csv", index=False)
    pd.DataFrame(tune_rows).to_csv(TABLES / f"tuning_{ticker}.csv", index=False)
    trade.to_csv(TABLES / f"trading_{tag}_{ticker}.csv", index=False)
    expo.to_csv(TABLES / f"exposure_{tag}_{ticker}.csv", index=False)

    cost = cfg["backtest"]["cost_bps"]
    period = f"{ticker} {tag} period"
    equity_curves({k: run_bt(s, open_, cost)[0] for k, s in signals.items()},
                  f"{period}, {cost} bps per side", FIGURES / f"equity_{tag}_{ticker}.png")
    cost_sensitivity(trade, list(signals), f"{period}: Sharpe vs cost",
                     FIGURES / f"cost_sensitivity_{tag}_{ticker}.png")
    confusion_matrices(cms, f"{period}: confusion matrices", FIGURES / f"confusion_{tag}_{ticker}.png")
    if "RF" in models:
        model, cols = models["RF"]
        pi = permutation_importance(model, eval_set[cols], eval_set["y"], scoring="roc_auc",
                                    n_repeats=20, random_state=seed, n_jobs=-1)
        imp = pd.Series(pi.importances_mean, index=cols)
        imp.rename("auc_drop").to_csv(TABLES / f"importance_rf_{tag}_{ticker}.csv")
        feature_importance(imp, f"{period}: RF permutation importance",
                           FIGURES / f"importance_rf_{tag}_{ticker}.png")

    pd.set_option("display.width", 220)
    print(f"\n=== {ticker}  train {len(train)}  val {len(val)}  test {len(test)} rows ===")
    print(pd.DataFrame(clf_rows).drop(columns="best_params").round(3).to_string(index=False))
    print(trade[trade.cost_bps == cost].drop(columns="cost_bps").round(3).to_string(index=False))
    print(expo.drop(columns="cost_bps").round(3).to_string(index=False))


def run_walk_forward(ticker: str, cfg: dict, final: bool) -> None:
    """Yearly expanding-window walk-forward; pilot years end at val_end, final years are the test."""
    raw = load_raw(ticker)
    data = build_dataset(raw)
    val_end_year = pd.Timestamp(cfg["split"]["val_end"]).year
    if final:
        years = list(range(val_end_year + 1, data.index.max().year + 1))
    else:
        years = list(range(cfg["walk_forward"]["first_test_year"], val_end_year + 1))
    tag = "wf_test" if final else "wf_val"
    feats = [c for c in data.columns if c != "y"]
    bt, cost = cfg["backtest"], cfg["backtest"]["cost_bps"]
    grids = get_models(cfg["random_state"])

    oos = data.loc[str(years[0]):str(years[-1])]
    signals, probas, fold_info = {}, {}, []
    for label, (key, cols) in model_specs(cfg, feats).items():
        pipe, grid = grids[key]
        p, s, info = walk_forward_signals(data, pipe, grid, cols, years, threshold_fn(cfg))
        probas[label], signals[label] = p, s
        fold_info += [{"model": label, **i} for i in info]
    signals["Buy & Hold"] = buy_and_hold_signal(raw["Close"]).loc[oos.index]
    signals["MA 20/50"] = ma_crossover_signal(raw["Close"]).loc[oos.index]

    rows = []
    for year in years:
        idx = oos.loc[str(year)].index
        open_ = raw["Open"].loc[idx]
        market, _ = run_bt(signals["Buy & Hold"].loc[idx], open_, 0)
        for name, sig in signals.items():
            gross, pos = run_bt(sig.loc[idx], open_, 0)
            net, _ = run_bt(sig.loc[idx], open_, cost)
            row = {"year": year, "strategy": name,
                   **trading_metrics(net, pos, bt["annualization"], bt["risk_free_rate"]),
                   **{k: v for k, v in exposure_report(gross, net, market, pos,
                                                       bt["annualization"]).items()
                      if k in ("beta", "alpha_ann", "alpha_t")}}
            if name in probas:
                y = oos.loc[idx, "y"]
                row.update(classification_metrics(y, sig.loc[idx], probas[name].loc[idx]))
            rows.append(row)
    folds = pd.DataFrame(rows)

    # Whole walk-forward period, stitched: costs and exposure decomposition.
    open_ = raw["Open"].loc[oos.index]
    trade = evaluate_strategies(signals, open_, cfg, cfg["random_state"])
    expo = exposure_table(signals, open_, cfg)

    folds.to_csv(TABLES / f"{tag}_folds_{ticker}.csv", index=False)
    pd.DataFrame(fold_info).to_csv(TABLES / f"{tag}_params_{ticker}.csv", index=False)
    trade.to_csv(TABLES / f"{tag}_trading_{ticker}.csv", index=False)
    expo.to_csv(TABLES / f"{tag}_exposure_{ticker}.csv", index=False)
    span = f"{years[0]}-{years[-1]}"
    walk_forward_bars(folds[folds.strategy.isin(probas)], "roc_auc",
                      f"{ticker} walk-forward ROC-AUC by year ({span})",
                      FIGURES / f"{tag}_auc_{ticker}.png")
    walk_forward_bars(folds, "sharpe", f"{ticker} walk-forward Sharpe by year, {cost} bps ({span})",
                      FIGURES / f"{tag}_sharpe_{ticker}.png")
    cost_sensitivity(trade, list(signals), f"{ticker} walk-forward {span}: Sharpe vs cost",
                     FIGURES / f"{tag}_cost_sensitivity_{ticker}.png")
    equity_curves({k: run_bt(s, open_, cost)[0] for k, s in signals.items()},
                  f"{ticker} walk-forward {span}, {cost} bps per side",
                  FIGURES / f"{tag}_equity_{ticker}.png")

    print(f"\n=== {ticker} walk-forward {span} ===")
    cols = ["year", "strategy", "roc_auc", "share_pred_up", "sharpe", "beta", "alpha_ann"]
    print(folds[cols].round(3).to_string(index=False))
    print(trade[trade.cost_bps == cost].drop(columns="cost_bps").round(3).to_string(index=False))
    print(expo.drop(columns="cost_bps").round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--final", action="store_true", help="evaluate on the test set (run once)")
    ap.add_argument("--skip-walk-forward", action="store_true")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(ROOT / "config.yaml"))
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)

    if args.download:
        for t in cfg["tickers"]:
            download(t, cfg["start_date"], cfg["end_date"])
    checks = []
    for t in cfg["tickers"]:
        raw = load_raw(t)
        data = build_dataset(raw)
        tr, va, te = chronological_split(data, cfg["split"]["train_end"], cfg["split"]["val_end"])
        checks.append({"ticker": t, **check_data(raw), "model_rows": len(data),
                       "train_rows": len(tr), "val_rows": len(va), "test_rows": len(te),
                       "train_up_share": tr["y"].mean(), "val_up_share": va["y"].mean()})
    checks = pd.DataFrame(checks)
    checks.to_csv(TABLES / "data_checks.csv", index=False)
    print(checks.round(3).T.to_string())
    for t in cfg["tickers"]:
        run_ticker(t, cfg, args.final)
        if not args.skip_walk_forward:
            run_walk_forward(t, cfg, args.final)


if __name__ == "__main__":
    main()
