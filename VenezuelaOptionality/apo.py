"""Average price option (APO) on the window's front-line average.

The APO settles on the same index as the cargo: the plain average of CO1 over
the window quote days, including any roll gap. It is priced by matching the
first two moments of the average to a lognormal (Levy), under the engine's
model: driftless lognormal per contract, one step per quote day, and a known
multiplicative jump (1 + roll_gap) for quotes on or after the roll.

State at a close: `known_sum` of window quotes already fixed, `p` today's
quote, and `c` = the roll multiplier of each future window quote relative to
today's contract (future quote k is k+1 steps away).
"""
import numpy as np
from scipy.stats import norm


def average_moments(p, n_total, c, sigma_d):
    """E[B], E[B^2] of B = (1/n_total) * sum of future quotes."""
    c = np.asarray(c, float)
    k = np.arange(1, len(c) + 1)
    m1 = p * c.sum() / n_total
    cov = np.exp(sigma_d ** 2 * np.minimum.outer(k, k))
    m2 = p * p * (c @ cov @ c) / n_total ** 2
    return m1, m2


def apo_straddle(p, known_sum, n_total, c, sigma_d, strike):
    """Value of an APO call + put struck at `strike` on the full-window average."""
    k_eff = strike - known_sum / n_total
    if len(c) == 0:
        return abs(-k_eff)
    m1, m2 = average_moments(p, n_total, c, sigma_d)
    if k_eff <= 0:                       # the call is certain to finish in the money
        return m1 - k_eff
    v = np.sqrt(max(np.log(m2 / m1 ** 2), 1e-16))
    d1 = (np.log(m1 / k_eff) + 0.5 * v * v) / v
    call = m1 * norm.cdf(d1) - k_eff * norm.cdf(d1 - v)
    put = call - (m1 - k_eff)
    return call + put


def roll_multipliers(n_future, first_future_idx, roll_idx, roll_gap):
    """Roll multiplier of each future window quote, seen from the current contract."""
    idx = np.arange(first_future_idx, first_future_idx + n_future)
    if roll_idx is None or roll_idx < first_future_idx:
        return np.ones(n_future)
    return np.where(idx >= roll_idx, 1.0 + roll_gap, 1.0)


def apo_overlay(window_p, u, sigma_sell_d, roll_idx, roll_gap_path):
    """Short 1 APO straddle struck at u[0], sold at the BL close, delta-hedged daily with futures.

    window_p       window CO1 quotes (the settlement index)
    u              contract-consistent futures path: BL close then each window quote
    sigma_sell_d   daily vol the APO is sold and hedged at
    roll_gap_path  CO2/CO1 - 1 known at each close of u (len(u))
    Returns premium, naked and hedged PnL, vega (per 1.00 annual vol), hedge turnover.
    """
    n = len(window_p)
    strike = u[0]

    def value(p, i, sd):
        # i = number of window quotes already fixed (0 at the BL close)
        c = roll_multipliers(n - i, i, roll_idx if (roll_idx is not None and roll_idx >= i) else None,
                             float(roll_gap_path[i]))
        return apo_straddle(p, float(np.sum(window_p[:i])), n, c, sd, strike)

    # Price level at each close: the BL price, then the window quotes.
    levels = np.concatenate([[u[0]], window_p])
    prem = value(levels[0], 0, sigma_sell_d)
    bump = 0.01 / np.sqrt(252)
    vega = (value(levels[0], 0, sigma_sell_d + bump) - value(levels[0], 0, sigma_sell_d - bump)) / 0.02

    hedge, turnover, prev = 0.0, 0.0, 0.0
    for i in range(n):                    # closes 0..n-1 (BL close, then window days but the last)
        h = 1e-4 * levels[i]
        d = (value(levels[i] + h, i, sigma_sell_d) - value(levels[i] - h, i, sigma_sell_d)) / (2 * h)
        # d is per $ of CO1; a futures move on the contract-consistent path u is scaled to CO1 level.
        hedge += d * (u[i + 1] - u[i]) * levels[i] / u[i]
        turnover += abs(d - prev)
        prev = d
    turnover += abs(prev)
    payoff = abs(window_p.mean() - strike)
    return {"premium": prem, "naked": prem - payoff, "hedged": prem - payoff + hedge,
            "vega": vega, "hedge_turnover": turnover}
