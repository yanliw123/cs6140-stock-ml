"""End-to-end pipeline: data -> features -> split -> train -> backtest -> results/.

    python scripts/run_all.py --download   # fetch data/raw/*.csv from Yahoo Finance
    python scripts/run_all.py              # pilot: tune on train, evaluate on validation only
    python scripts/run_all.py --final      # refit on train+val, evaluate on test (run once)
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.backtest import backtest  # noqa: E402
from src.baselines import (always_up_prediction, buy_and_hold_signal,  # noqa: E402
                           exposure_matched_signal, ma_crossover_signal)
from src.data import check_data, download, load_raw  # noqa: E402
from src.features import build_dataset  # noqa: E402
from src.metrics import classification_metrics, trading_metrics  # noqa: E402
from src.models import get_models  # noqa: E402
from src.plots import equity_curves  # noqa: E402
from src.split import chronological_split  # noqa: E402
from src.train import fit_final, tune_on_validation  # noqa: E402

TABLES, FIGURES = ROOT / "results" / "tables", ROOT / "results" / "figures"
LAG_FEATURES = ["ret_1", "ret_2", "ret_3", "ret_5", "ret_10"]  # "simple history" feature set
N_RANDOM_SEEDS = 100


def evaluate_strategies(signals: dict, open_: pd.Series, cfg: dict, seed: int) -> pd.DataFrame:
    """Trading metrics for each signal plus exposure-matched random baselines, at each cost."""
    bt = cfg["backtest"]
    rows = []
    for cost in bt["cost_sensitivity_bps"]:
        for name, sig in signals.items():
            r = backtest(sig, open_, cost).iloc[2:]
            pos = sig.shift(2).fillna(0).iloc[2:]
            rows.append({"strategy": name, "cost_bps": cost,
                         **trading_metrics(r, pos, bt["annualization"], bt["risk_free_rate"])})
        for name, sig in signals.items():
            if name in ("Buy & Hold", "MA 20/50"):
                continue
            exposure = sig.mean()
            sims = []
            for s in range(N_RANDOM_SEEDS):
                rsig = exposure_matched_signal(sig.index, exposure, seed + s)
                r = backtest(rsig, open_, cost).iloc[2:]
                pos = rsig.shift(2).fillna(0).iloc[2:]
                sims.append(trading_metrics(r, pos, bt["annualization"], bt["risk_free_rate"]))
            sims = pd.DataFrame(sims)
            row = {"strategy": f"Random @ {name} exposure", "cost_bps": cost, **sims.mean().to_dict()}
            row["sharpe_std"] = sims["sharpe"].std()
            row["cum_return_std"] = sims["cum_return"].std()
            rows.append(row)
    return pd.DataFrame(rows)


def run_ticker(ticker: str, cfg: dict, final: bool) -> None:
    raw = load_raw(ticker)
    data = build_dataset(raw)
    train, val, test = chronological_split(data, cfg["split"]["train_end"], cfg["split"]["val_end"])
    seed, thr = cfg["random_state"], cfg["backtest"]["signal_threshold"]
    feats = [c for c in data.columns if c != "y"]
    eval_set = test if final else val
    tag = "test" if final else "val"

    model_specs = {"LR (lags only)": ("logreg", LAG_FEATURES), "LR": ("logreg", feats),
                   "RF": ("rf", feats)}
    grids = get_models(seed)
    clf_rows, tune_rows, signals = [], [], {}
    for label, (key, cols) in model_specs.items():
        pipe, grid = grids[key]
        best, score, allres = tune_on_validation(pipe, grid, train[cols], train["y"],
                                                 val[cols], val["y"])
        tune_rows += [{"model": label, "params": str(p), "val_auc": s} for p, s in allres]
        fit_data = pd.concat([train, val]) if final else train
        model = fit_final(pipe, best, fit_data[cols], fit_data["y"])
        proba = model.predict_proba(eval_set[cols])[:, 1]
        pred = (proba > thr).astype(int)
        clf_rows.append({"model": label, "best_params": str(best),
                         **classification_metrics(eval_set["y"], pred, proba)})
        signals[label] = pd.Series(pred, index=eval_set.index)
    up = always_up_prediction(eval_set.index)
    clf_rows.append({"model": "Always-Up", "best_params": "",
                     **classification_metrics(eval_set["y"], up, np.full(len(up), 0.5))})

    close = raw["Close"]
    signals["Buy & Hold"] = buy_and_hold_signal(close).loc[eval_set.index]
    signals["MA 20/50"] = ma_crossover_signal(close).loc[eval_set.index]
    open_ = raw["Open"].loc[eval_set.index]
    trade = evaluate_strategies(signals, open_, cfg, seed)

    pd.DataFrame(clf_rows).to_csv(TABLES / f"classification_{tag}_{ticker}.csv", index=False)
    pd.DataFrame(tune_rows).to_csv(TABLES / f"tuning_{ticker}.csv", index=False)
    trade.to_csv(TABLES / f"trading_{tag}_{ticker}.csv", index=False)
    cost = cfg["backtest"]["cost_bps"]
    equity_curves({k: backtest(s, open_, cost).iloc[2:] for k, s in signals.items()},
                  f"{ticker} {tag} period, {cost} bps per side", FIGURES / f"equity_{tag}_{ticker}.png")

    pd.set_option("display.width", 200)
    print(f"\n=== {ticker}  train {len(train)}  val {len(val)}  test {len(test)} rows ===")
    print(pd.DataFrame(clf_rows).drop(columns="best_params").round(3).to_string(index=False))
    print(trade[trade.cost_bps == cost].drop(columns="cost_bps").round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--final", action="store_true", help="evaluate on the test set (run once)")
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


if __name__ == "__main__":
    main()
