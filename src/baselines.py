"""Baselines to compare the integrated system against."""

import pandas as pd
from config import START_CASH, FEE


def rsi_rule_decide(day, pf):
    """Standard rule: buy when RSI < 30 (oversold), sell when RSI > 70 (overbought)."""
    if day.RSI < 30:
        return "BUY"
    if day.RSI > 70:
        return "SELL"
    return "HOLD"


def run_buy_and_hold(df, start_cash=START_CASH):
    """Invest all cash on day 1 (paying the fee once) and never sell."""
    shares = start_cash * (1 - FEE) / df["Close"].iloc[0]
    log = pd.DataFrame({
        "Date": df["Date"].values,
        "Close": df["Close"].values,
        "Action": ["BUY"] + ["HOLD"] * (len(df) - 1),
        "Value": shares * df["Close"].values,
    })
    return log, []
