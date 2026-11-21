# Backtester part A: the portfolio and how a single trade changes it

START_CASH = 100_000    # starting money in Rs.
TRADE_FRACTION = 0.25   # each BUY uses 25% of cash; each SELL sells 25% of shares held
FEE = 0.001             # 0.1% transaction cost on every trade


class Portfolio:
    def __init__(self, cash=START_CASH):
        self.cash = cash
        self.shares = 0.0   # fractional shares allowed, since the KSE100 is an index

    def value(self, price):
        # Total worth = cash + shares valued at the current price
        return self.cash + self.shares * price

    def exposure(self, price):
        # Share of the portfolio that is invested in shares (0 to 1)
        total = self.value(price)
        return (self.shares * price) / total if total > 0 else 0.0

    def execute(self, action, price):
        # Carry out BUY, SELL or HOLD at the given price
        if action == "BUY" and self.cash > 0:
            amount = self.cash * TRADE_FRACTION     # money spent
            fee = amount * FEE                      # fee taken from that money
            self.shares += (amount - fee) / price   # shares actually bought
            self.cash -= amount
        elif action == "SELL" and self.shares > 0:
            sold = self.shares * TRADE_FRACTION     # shares sold
            proceeds = sold * price
            fee = proceeds * FEE
            self.shares -= sold
            self.cash += proceeds - fee
        # HOLD (or an impossible trade) does nothing
