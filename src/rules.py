"""
Propositional rule layer: hard safety checks that approve or veto
the action proposed by the fuzzy engine.
"""

from config import TRADE_FRACTION, FEE


def apply_rules(action, pf, price, p):
    """Return the approved action: the same action, or HOLD if a rule blocks it."""
    if action == "BUY":
        # Rule 1: no cash -> cannot buy
        if pf.cash <= 0:
            return "HOLD"
        # Rule 2: the buy must not push exposure above the limit
        spend = pf.cash * TRADE_FRACTION
        shares_value_after = pf.shares * price + spend * (1 - FEE)
        value_after = pf.value(price) - spend * FEE
        if shares_value_after / value_after > p["max_exposure"]:
            return "HOLD"
    elif action == "SELL":
        # Rule 3: no shares -> cannot sell
        if pf.shares <= 0:
            return "HOLD"
    return action
