"""
Fuzzy engine: turns RSI, crossover % and portfolio exposure into one score
from -1 (strong sell) to +1 (strong buy).

Written from scratch with plain Python so every step can be explained.
"""

# Starting settings. Simulated annealing (annealing.py) tunes these on the train data.
DEFAULT_PARAMS = {
    "rsi_lo": 30.0,         # RSI at or below this is fully "low"
    "rsi_hi": 70.0,         # RSI at or above this is fully "high"
    "cross_scale": 2.0,     # crossover % at +/- this is fully "positive" / "negative"
    "exp_lo": 0.30,         # exposure at or below this is fully "low"
    "exp_hi": 0.70,         # exposure at or above this is fully "high"
    "buy_cut": 0.5,         # score at or above this proposes BUY
    "sell_cut": -0.5,       # score at or below this proposes SELL
    "max_exposure": 0.70,   # rule layer: never let exposure go above this
}


def _shoulder_low(x, full, zero):
    """1 when x <= full, falling in a straight line to 0 at x = zero."""
    if x <= full:
        return 1.0
    if x >= zero:
        return 0.0
    return (zero - x) / (zero - full)


def _shoulder_high(x, zero, full):
    """0 when x <= zero, rising in a straight line to 1 at x = full."""
    if x >= full:
        return 1.0
    if x <= zero:
        return 0.0
    return (x - zero) / (full - zero)


def _triangle(x, left, peak, right):
    """0 outside (left, right), rising to 1 at the peak."""
    if x <= left or x >= right:
        return 0.0
    if x <= peak:
        return (x - left) / (peak - left)
    return (right - x) / (right - peak)


def fuzzy_score(rsi, cross_pct, exposure, p=DEFAULT_PARAMS):
    """Return a score in [-1, +1]. Positive leans BUY, negative leans SELL."""
    # 1. Fuzzify: how strongly does each input belong to each label (0 to 1)?
    r_low = _shoulder_low(rsi, p["rsi_lo"], 50.0)
    r_med = _triangle(rsi, p["rsi_lo"], 50.0, p["rsi_hi"])
    r_high = _shoulder_high(rsi, 50.0, p["rsi_hi"])

    s = p["cross_scale"]
    c_neg = _shoulder_low(cross_pct, -s, 0.0)
    c_zero = _triangle(cross_pct, -s, 0.0, s)
    c_pos = _shoulder_high(cross_pct, 0.0, s)

    e_low = _shoulder_low(exposure, p["exp_lo"], 0.5)
    e_high = _shoulder_high(exposure, 0.5, p["exp_hi"])

    # 2. Rules: (strength, output value). AND = the smaller of the two degrees.
    rules = [
        (min(r_low, c_pos), 1.0),    # 1  RSI low  & crossover positive  -> strong buy
        (min(r_low, c_zero), 0.5),   # 2  RSI low  & crossover near zero -> buy
        (min(r_low, c_neg), 0.0),    # 3  RSI low  & crossover negative  -> hold (still falling)
        (min(r_med, c_pos), 0.5),    # 4  RSI medium & positive          -> buy
        (min(r_med, c_zero), 0.0),   # 5  RSI medium & near zero         -> hold
        (min(r_med, c_neg), -0.5),   # 6  RSI medium & negative          -> sell
        (min(r_high, c_neg), -1.0),  # 7  RSI high & negative            -> strong sell
        (min(r_high, c_zero), -0.5), # 8  RSI high & near zero           -> sell
        (min(r_high, c_pos), 0.0),   # 9  RSI high & positive            -> hold
        (e_low, 0.5),                # 10 exposure low                   -> lean buy
        (e_high, -0.5),              # 11 exposure high                  -> lean sell
    ]

    # 3. Defuzzify: weighted average of the rule outputs.
    total = sum(w for w, _ in rules)
    if total == 0:
        return 0.0
    return sum(w * v for w, v in rules) / total


if __name__ == "__main__":
    # Worked example from the design: RSI 35, crossover +1%, exposure 40% -> about +0.56
    print(round(fuzzy_score(35, 1.0, 0.40), 4))
