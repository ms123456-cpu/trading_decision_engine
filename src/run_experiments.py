"""
Runs the whole project end to end:
  baselines -> untuned system -> simulated annealing (train data only) -> final test.

Usage (from the project root):  python src/run_experiments.py
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from annealing import anneal
from backtester import run_backtest
from baselines import rsi_rule_decide, run_buy_and_hold
from decide import make_decide
from fuzzy_engine import DEFAULT_PARAMS
from metrics import compute_metrics

ROOT = Path(__file__).resolve().parent.parent
MIN_TRADES = 20   # annealing is penalised for settings that barely trade


def load(name):
    df = pd.read_csv(ROOT / "data" / "processed" / name, parse_dates=["Date"])
    # Crossover as a % of the long average, so it means the same in 2004 and 2024
    df["Crossover_pct"] = df["Crossover"] / df["MA_long"] * 100
    return df


def evaluate(df, name):
    """Run all four systems on df; return a table of metrics and the daily logs."""
    systems = {
        "Buy and hold": run_buy_and_hold(df),
        "RSI rule": run_backtest(df, rsi_rule_decide),
        "Fuzzy + rules (untuned)": run_backtest(df, make_decide(DEFAULT_PARAMS)),
    }
    if name in TUNED:
        systems["Fuzzy + rules + annealing (tuned)"] = run_backtest(df, make_decide(TUNED[name]))
    rows = {k: compute_metrics(*v) for k, v in systems.items()}
    table = pd.DataFrame(rows).T.astype({"n_trades": int})
    return table, {k: v[0] for k, v in systems.items()}


def main():
    global TUNED
    TUNED = {}
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=300, help="annealing steps")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    train, test = load("train.csv"), load("test.csv")
    out = ROOT / "results"
    (out / "tables").mkdir(parents=True, exist_ok=True)
    (out / "plots").mkdir(parents=True, exist_ok=True)

    # --- Simulated annealing: uses TRAIN data only ---
    # The train data is cut into two chronological folds. A setting is only good
    # if it works in BOTH periods, which discourages fitting one period too closely.
    fold1 = train[train["Date"] < "2012-01-01"]    # 2004-2011 (includes the 2008 crash)
    fold2 = train[train["Date"] >= "2012-01-01"]   # 2012-2019
    print(f"Fold 1: {len(fold1)} rows, Fold 2: {len(fold2)} rows")

    def objective(params):
        decide_fn = make_decide(params)
        scores = []
        for fold in (fold1, fold2):
            m = compute_metrics(*run_backtest(fold, decide_fn))
            score = m["sharpe"]
            if m["n_trades"] < MIN_TRADES:      # penalty for settings that barely trade
                score -= (MIN_TRADES - m["n_trades"]) / MIN_TRADES
            scores.append(score)
        return sum(scores) / len(scores)        # average over the two folds

    print(f"Annealing for {args.steps} steps on the train data...")
    best, best_score, history = anneal(objective, DEFAULT_PARAMS, steps=args.steps, seed=args.seed)
    TUNED["train"] = TUNED["test"] = best
    print("Best average fold score:", round(best_score, 3))
    print("Best settings:", {k: round(v, 3) for k, v in best.items()})

    # --- Evaluate (the test set is used here, once, after all tuning is finished) ---
    train_table, _ = evaluate(train, "train")
    test_table, test_logs = evaluate(test, "test")
    print("\nTRAIN results (2004-2019)\n", train_table.to_string())
    print("\nTEST results (2020-Aug 2024)\n", test_table.to_string())

    # --- Save outputs ---
    train_table.to_csv(out / "tables" / "results_train.csv")
    test_table.to_csv(out / "tables" / "results_test.csv")
    (out / "best_params.json").write_text(json.dumps(best, indent=2))

    plt.figure(figsize=(9, 5))
    for name, log in test_logs.items():
        plt.plot(log["Date"], log["Value"], label=name)
    plt.title("Portfolio value on the test period"); plt.ylabel("Rs."); plt.legend(); plt.tight_layout()
    plt.savefig(out / "plots" / "equity_test.png", dpi=150); plt.close()

    steps, cur, bst = zip(*history)
    plt.figure(figsize=(8, 4))
    plt.plot(steps, cur, alpha=0.5, label="current"); plt.plot(steps, bst, label="best so far")
    plt.title("Simulated annealing progress (average fold Sharpe)"); plt.xlabel("step"); plt.legend(); plt.tight_layout()
    plt.savefig(out / "plots" / "annealing_progress.png", dpi=150); plt.close()
    print("\nSaved tables, settings and plots in the results folder.")


if __name__ == "__main__":
    main()