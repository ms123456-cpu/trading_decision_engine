"""
Backtester: simulates trading through a dataset day by day.

Each day: (1) execute yesterday's decision at today's Close, (2) record the
portfolio, (3) ask decide() for tomorrow's action. Decisions never use
information from the day they are executed on.
"""

import pandas as pd
from config import START_CASH, TRADE_FRACTION, FEE


class Portfolio:
    def __init__(self, cash=START_CASH):
        self.cash = cash
        self.shares = 0.0          # fractional shares allowed (the KSE100 is an index)
        self.cost_basis = 0.0      # money spent on the shares currently held
        self.trade_pnls = []       # profit or loss of every SELL (used for win rate)

    def value(self, price):
        return self.cash + self.shares * price

    def exposure(self, price):
        total = self.value(price)
        return (self.shares * price) / total if total > 0 else 0.0

    def execute(self, action, price):
        """Carry out the action; return what was actually done."""
        if action == "BUY" and self.cash > 0:
            amount = self.cash * TRADE_FRACTION
            fee = amount * FEE
            self.shares += (amount - fee) / price
            self.cost_basis += amount
            self.cash -= amount
            return "BUY"
        if action == "SELL" and self.shares > 0:
            sold = self.shares * TRADE_FRACTION
            proceeds = sold * price
            fee = proceeds * FEE
            cost_of_sold = self.cost_basis * TRADE_FRACTION
            self.trade_pnls.append(proceeds - fee - cost_of_sold)
            self.cost_basis -= cost_of_sold
            self.shares -= sold
            self.cash += proceeds - fee
            return "SELL"
        return "HOLD"


def run_backtest(df, decide_fn, start_cash=START_CASH):
    """Run decide_fn through df. Returns (daily log, list of SELL profits)."""
    pf = Portfolio(start_cash)
    pending = "HOLD"
    rows = []
    for day in df.itertuples(index=False):
        done = pf.execute(pending, day.Close)          # yesterday's decision
        rows.append((day.Date, day.Close, done, pf.value(day.Close)))
        pending = decide_fn(day, pf)                   # tomorrow's decision
    log = pd.DataFrame(rows, columns=["Date", "Close", "Action", "Value"])
    return log, pf.trade_pnls
