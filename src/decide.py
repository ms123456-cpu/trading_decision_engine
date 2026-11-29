"""
decide(day, portfolio) -> "BUY" / "SELL" / "HOLD"
Chains: fuzzy score -> proposed action -> rule layer -> final action.
"""

from fuzzy_engine import fuzzy_score, DEFAULT_PARAMS
from rules import apply_rules


def make_decide(params=None):
    """Build a decide function using the given settings (defaults for any missing)."""
    p = {**DEFAULT_PARAMS, **(params or {})}

    def decide(day, pf):
        exposure = pf.exposure(day.Close)
        score = fuzzy_score(day.RSI, day.Crossover_pct, exposure, p)
        if score >= p["buy_cut"]:
            proposed = "BUY"
        elif score <= p["sell_cut"]:
            proposed = "SELL"
        else:
            proposed = "HOLD"
        return apply_rules(proposed, pf, day.Close, p)

    return decide
