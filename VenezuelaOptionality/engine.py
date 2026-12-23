"""Monte Carlo valuation of the min-2-day-average purchase price.

Model: each Brent contract is a driftless lognormal martingale with daily vol
sigma_d (one step per quote day). The front line CO1 jumps to the next
contract on the roll day, by a known relative gap (CO2/CO1 - 1 as seen today).

State at the close of a quote day:
    known      window quotes already fixed (possibly none, before the window)
    p_now      latest quote (the last known window quote, or the price at BL)
    n_future   window quotes still to come
    gap_steps  quote steps from p_now to the first future window quote
               (1 inside the window; >= 1 from a BL date)
    roll_step  index of the simulated step on which CO1 rolls, or None

evaluate_state returns
    exp_cost   E[min over consecutive-quote pairs of (p_i + p_{i+1}) / 2]
    exp_avg    E[plain window average]
    delta      E[d cost / d p_next]: the pathwise sensitivity of the cost to the
               next window quote. The minimum-variance hedge fixes a cumulative
               1 - delta of the cargo's sale price by the close of today.

Random numbers are common across calls (fixed seed per path length, antithetic),
so deltas and vol bumps are smooth in the inputs.
"""
from functools import lru_cache

import numpy as np

DEFAULT_PATHS = 4000


@lru_cache(maxsize=64)
def _normals(n_steps, n_paths):
    rng = np.random.default_rng(1000 + n_steps)
    z = rng.standard_normal((n_paths // 2, n_steps))
    z = np.vstack([z, -z])
    z.setflags(write=False)
    return z


def relative_paths(n_steps, sigma_d, roll_step=None, roll_gap=0.0, n_paths=DEFAULT_PATHS):
    """(n_paths, n_steps) prices relative to today's; column j is after j+1 quote steps."""
    z = _normals(n_steps, n_paths)
    steps = np.arange(1, n_steps + 1)
    x = np.exp(sigma_d * np.cumsum(z, axis=1) - 0.5 * sigma_d ** 2 * steps)
    if roll_step is not None and 0 <= roll_step < n_steps:
        x[:, roll_step:] *= 1.0 + roll_gap
    return x


def known_pair_min(known):
    known = np.asarray(known, dtype=float)
    if len(known) < 2:
        return np.inf
    return float(((known[:-1] + known[1:]) / 2.0).min())


def evaluate_state(known, p_now, n_future, sigma_d, gap_steps=1, roll_step=None, roll_gap=0.0,
                   n_paths=DEFAULT_PATHS):
    known = np.asarray(known, dtype=float)
    j = len(known)
    m_known = known_pair_min(known)
    if n_future == 0:
        return {"exp_cost": m_known, "exp_avg": known.mean(), "delta": 0.0}

    n_steps = gap_steps - 1 + n_future
    fut = p_now * relative_paths(n_steps, sigma_d, roll_step, roll_gap, n_paths)[:, gap_steps - 1:]
    seq = np.hstack([np.full((fut.shape[0], 1), known[-1]), fut]) if j >= 1 else fut
    pairs = (seq[:, :-1] + seq[:, 1:]) / 2.0

    if pairs.shape[1] == 0:          # single future quote and nothing known: no pair yet
        cost = np.full(fut.shape[0], m_known)
        k = np.zeros(fut.shape[0], dtype=int)
    else:
        k = pairs.argmin(axis=1)
        pmin = pairs[np.arange(len(k)), k]
        cost = np.minimum(m_known, pmin)

    rows = np.arange(len(k))
    f1 = fut[:, 0]
    if pairs.shape[1] == 0:
        d = np.zeros_like(f1)
    else:
        d = pairs[rows, k] / f1
        if j >= 1:
            d = np.where(k == 0, 0.5, d)          # pair (last known, next): only half moves
        d = np.where(pmin < m_known, d, 0.0)       # a pair already fixed is the minimum

    exp_avg = (known.sum() + fut.sum(axis=1).mean()) / (j + n_future)
    return {"exp_cost": float(cost.mean()), "exp_avg": float(exp_avg), "delta": float(d.mean())}


def option_value(known, p_now, n_future, sigma_d, **kw):
    """E[window average] - E[cost]: expected PnL of the TWAP hedge from this state."""
    r = evaluate_state(known, p_now, n_future, sigma_d, **kw)
    return r["exp_avg"] - r["exp_cost"]


def option_vega(known, p_now, n_future, sigma_d, bump=0.01 / np.sqrt(252), **kw):
    """d value / d annual vol (per 1.00 of vol), by a common-random-number bump."""
    up = option_value(known, p_now, n_future, sigma_d + bump, **kw)
    dn = option_value(known, p_now, n_future, max(sigma_d - bump, 1e-6), **kw)
    return (up - dn) / (2 * bump * np.sqrt(252))
