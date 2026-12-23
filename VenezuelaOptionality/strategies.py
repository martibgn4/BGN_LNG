"""Sale-fixing strategies over the pricing window.

A strategy fixes the sale price of fractions of the cargo on window quote days,
at that day's front-line settlement (in practice a TAS futures sale). The
cumulative fraction fixed after day i is S_i, with S_{N-1} = 1. Its PnL is

    pnl = sum_i (S_i - S_{i-1}) * p_i  -  min_i (p_i + p_{i+1}) / 2

A strategy only sees information up to the close of day i (lag 0: the decision
is taken just before the settlement, using the settlement as a proxy).

Identity worth keeping in mind: sum_i (S_i - S_{i-1}) p_i = p_N - sum_i S_i (p_{i+1} - p_i).
If each contract is a martingale and there is no roll inside the window, every
strategy has the same expected sale price, so the same expected PnL. Strategies
then differ only in risk, or in how they use real drift (mean reversion,
momentum, and the deterministic roll gap).
"""
from dataclasses import dataclass, field

import numpy as np

from engine import evaluate_state, known_pair_min


@dataclass
class Window:
    """Everything a strategy may see, as arrays over the N window quote days."""
    p: np.ndarray                  # front-line settlements
    sigma_d: np.ndarray            # daily vol known at each close (implied / sqrt 252)
    roll_idx: int | None = None    # window day on which CO1 rolls (first day of the new contract)
    roll_gap: np.ndarray = None    # CO2/CO1 - 1 as known at each close (the gap still to come)
    _delta_cache: dict = field(default_factory=dict, repr=False)

    @property
    def n(self):
        return len(self.p)

    def delta(self, i):
        """Hedge delta at the close of day i, from engine.evaluate_state (cached)."""
        if i not in self._delta_cache:
            roll_step = None
            if self.roll_idx is not None and self.roll_idx > i:
                roll_step = self.roll_idx - i - 1
            gap = 0.0 if self.roll_gap is None else float(self.roll_gap[i])
            r = evaluate_state(self.p[:i + 1], self.p[i], self.n - i - 1, float(self.sigma_d[i]),
                               gap_steps=1, roll_step=roll_step, roll_gap=gap)
            self._delta_cache[i] = r["delta"]
        return self._delta_cache[i]


def cost(p):
    return known_pair_min(p)


def pnl_from_schedule(p, s):
    s = np.asarray(s, dtype=float)
    w = np.diff(np.concatenate([[0.0], s]))
    return float(w @ p - cost(p)), float(np.abs(w).sum())


# ---------------------------------------------------------------- strategies
# Each returns the cumulative schedule S (length N, last element 1).

def twap(win):
    return np.arange(1, win.n + 1) / win.n


def delta_hedge(win):
    """Minimum-variance hedge: S_i = 1 - delta_i. Buys back when the price falls to the minimum."""
    s = np.array([1.0 - win.delta(i) for i in range(win.n - 1)] + [1.0])
    return np.clip(s, 0.0, 1.0)


def delta_ratchet(win):
    """Delta hedge that never buys back: S_i = max(S_{i-1}, 1 - delta_i)."""
    return np.maximum.accumulate(delta_hedge(win))


def _paced(win, tilt):
    """Sell the remaining quantity evenly over the remaining days, scaled by tilt(i) >= 0."""
    s, done = np.zeros(win.n), 0.0
    for i in range(win.n):
        left = win.n - i
        if left == 1:
            done = 1.0
        else:
            done += min((1.0 - done) / left * tilt(i), 1.0 - done)
        s[i] = done
    return s


def tilt_vs_average(k, cap=3.0):
    """Sell more when the price is above its cumulative window average, less when below.

    tilt = clip(1 + k * z, 0, cap), z = ln(p_i / avg(p_1..p_i)) / sigma_d.
    """
    def run(win):
        def tilt(i):
            z = np.log(win.p[i] / win.p[:i + 1].mean()) / win.sigma_d[i]
            return float(np.clip(1.0 + k * z, 0.0, cap))
        return _paced(win, tilt)
    run.__name__ = f"tilt_avg_k{k:g}"
    return run


def tilt_vs_min(k, cap=3.0):
    """Same idea, measured from the running minimum pair average (what actually sets our cost).

    z = ln(p_i / running min) / sigma_d; neutral pace at z = 1, slower nearer the minimum.
    """
    def run(win):
        def tilt(i):
            if i == 0:
                return 1.0
            m = known_pair_min(win.p[:i + 1])
            z = np.log(win.p[i] / m) / win.sigma_d[i]
            return float(np.clip(1.0 + k * (z - 1.0), 0.0, cap))
        return _paced(win, tilt)
    run.__name__ = f"tilt_min_k{k:g}"
    return run


def lock_on_gain(theta):
    """Fix everything the first day the price is theta daily sigmas above the running minimum; else TWAP pace.

    Once fully fixed, PnL >= p_i - m_i > 0 whatever happens next: the cost can only fall.
    """
    def run(win):
        def tilt(i):
            if i == 0:
                return 1.0
            m = known_pair_min(win.p[:i + 1])
            return 1e9 if np.log(win.p[i] / m) >= theta * win.sigma_d[i] else 1.0
        return _paced(win, tilt)
    run.__name__ = f"lock_theta{theta:g}"
    return run


def roll_aware_twap(threshold=0.005):
    """TWAP, but only on pre-roll days before a backwardated roll, only on post-roll days before a contango roll.

    Uses the CO2/CO1 spread known at the first close; the roll date is on the exchange calendar.
    """
    def run(win):
        r = win.roll_idx
        g = 0.0 if win.roll_gap is None else float(win.roll_gap[0])
        if r is None or r <= 0 or abs(g) < threshold:
            return twap(win)
        days = np.arange(win.n)
        use = days < r if g < 0 else days >= r
        # The first close already happened when we learn g; keep day 0 eligible for pre-roll selling.
        w = use / use.sum()
        return np.cumsum(w)
    run.__name__ = f"roll_aware_twap"
    return run


def delta_roll_topup(f, threshold=0.005):
    """Sell-only delta hedge, plus: on the last close before a backwardated roll, fix a
    fraction f of whatever is still unsold (f=1 sells everything before the roll).

    The delta hedge alone holds back ahead of the roll and so sells after the drop;
    the top-up puts back the deterministic part the minimum-variance hedge ignores.
    """
    def run(win):
        r = win.roll_idx
        s, done = np.zeros(win.n), 0.0
        for i in range(win.n):
            target = 1.0 if i == win.n - 1 else 1.0 - win.delta(i)
            done = max(done, min(max(target, 0.0), 1.0))
            g = 0.0 if win.roll_gap is None else float(win.roll_gap[i])
            if r is not None and i == r - 1 and g < -threshold:
                done += f * (1.0 - done)
            s[i] = done
        return s
    run.__name__ = f"delta_roll_f{f:g}"
    return run


def default_book():
    """The strategy set used in the research, keyed by display name."""
    book = {"TWAP (baseline)": twap,
            "Delta hedge": delta_hedge,
            "Delta, sell-only": delta_ratchet,
            "Roll-aware TWAP": roll_aware_twap(),
            "Delta sell-only + roll top-up 50%": delta_roll_topup(0.5),
            "Delta sell-only + roll top-up 100%": delta_roll_topup(1.0)}
    for k in (0.25, 0.5, 1.0, 2.0):
        book[f"Tilt vs avg k={k:g}"] = tilt_vs_average(k)
    for k in (0.25, 0.5, 1.0):
        book[f"Tilt vs min k={k:g}"] = tilt_vs_min(k)
    for th in (0.0, 1.0, 2.0):
        book[f"Lock on gain {th:g}σ"] = lock_on_gain(th)
    return book
