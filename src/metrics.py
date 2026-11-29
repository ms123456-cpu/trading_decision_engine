"""Performance metrics computed from a backtest log."""

import math
from config import TRADING_DAYS


def compute_metrics(log, trade_pnls):
    value = log["Value"]
    daily = value.pct_change().dropna()

    total_return = (value.iloc[-1] / value.iloc[0] - 1) * 100
    std = daily.std()
    sharpe = (daily.mean() / std) * math.sqrt(TRADING_DAYS) if std and std > 0 else 0.0
    max_drawdown = ((value / value.cummax()) - 1).min() * 100
    win_rate = (sum(p > 0 for p in trade_pnls) / len(trade_pnls) * 100
                if trade_pnls else float("nan"))
    n_trades = int((log["Action"] != "HOLD").sum())

    return {
        "total_return_%": round(total_return, 2),
        "sharpe": round(sharpe, 3),
        "max_drawdown_%": round(max_drawdown, 2),
        "win_rate_%": round(win_rate, 1) if win_rate == win_rate else float("nan"),
        "n_trades": n_trades,
    }
