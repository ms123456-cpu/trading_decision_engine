"""
Simulated annealing: searches for the fuzzy/rule settings with the best score.

Idea: start with a setting, change one value slightly, keep the change if the
score improves, and sometimes keep a worse one (less often as the "temperature"
cools) so the search does not get stuck in a poor setting.
"""

import math
import random

# (lowest, highest) allowed value for each tunable setting
BOUNDS = {
    "rsi_lo": (15.0, 45.0),
    "rsi_hi": (55.0, 85.0),
    "cross_scale": (0.5, 8.0),
    "exp_lo": (0.10, 0.45),
    "exp_hi": (0.55, 0.90),
    "buy_cut": (0.10, 0.90),
    "sell_cut": (-0.90, -0.10),
    "max_exposure": (0.30, 1.00),
}


def _neighbor(params, rng):
    new = dict(params)
    for key in rng.sample(list(BOUNDS), k=rng.choice([1, 2])):
        low, high = BOUNDS[key]
        new[key] = min(high, max(low, new[key] + rng.gauss(0, 0.15 * (high - low))))
    return new


def anneal(objective, start, steps=300, t0=0.3, cooling=0.985, seed=42):
    """Maximise objective(params). Returns (best params, best score, history)."""
    rng = random.Random(seed)
    current, current_score = dict(start), objective(start)
    best, best_score = dict(current), current_score
    history = [(0, current_score, best_score)]
    temp = t0
    for step in range(1, steps + 1):
        candidate = _neighbor(current, rng)
        score = objective(candidate)
        delta = score - current_score
        if delta > 0 or rng.random() < math.exp(delta / temp):
            current, current_score = candidate, score
        if current_score > best_score:
            best, best_score = dict(current), current_score
        history.append((step, current_score, best_score))
        temp *= cooling
    return best, best_score, history
