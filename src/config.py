"""Backtester rules agreed by the team. Change them here, in one place."""

START_CASH = 100_000     # starting money in Rs.
TRADE_FRACTION = 0.25    # each BUY spends 25% of cash; each SELL sells 25% of shares held
FEE = 0.001              # 0.1% transaction cost on every trade
TRADING_DAYS = 252       # trading days per year (used to annualise the Sharpe ratio)
