"""Forecast skill against the zero (no-change) forecast.

The zero forecast is the benchmark: for a futures contract it is the market's
own forecast, i.e. the random walk. All tests are one-sided (model better).

Overlap and intraday dependence: forecasts are made every bar with h-bar
horizons, so errors overlap, and errors within a day are correlated. The DM
test is therefore run on *daily sums* of the loss differential, with a
Newey-West variance (lag 1) across days and the HLN small-sample correction.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def oos_r2(y: np.ndarray, pred: np.ndarray) -> float:
    return float(1 - np.sum((y - pred) ** 2) / np.sum(y ** 2))


def dm_daily(y: np.ndarray, pred: np.ndarray, day: np.ndarray) -> tuple[float, float, int]:
    """(statistic, one-sided p, n_days). d > 0 when the model beats zero."""
    d = y ** 2 - (y - pred) ** 2
    dd = pd.Series(d).groupby(np.asarray(day)).sum().to_numpy()
    n = len(dd)
    if n < 10:
        return np.nan, np.nan, n
    mu = dd.mean()
    x = dd - mu
    g0 = np.mean(x * x)
    g1 = np.mean(x[1:] * x[:-1])
    var = (g0 + 2 * 0.5 * g1) / n
    if var <= 0:
        return np.nan, np.nan, n
    stat = mu / np.sqrt(var)
    h = 1
    stat *= np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    p = 1 - stats.t.cdf(stat, df=n - 1)
    return float(stat), float(p), n


def hit_rate(y: np.ndarray, pred: np.ndarray) -> float:
    m = (y != 0) & (pred != 0)
    return float(np.mean(np.sign(y[m]) == np.sign(pred[m]))) if m.any() else np.nan


def ic(y: np.ndarray, pred: np.ndarray) -> float:
    if np.std(pred) == 0:
        return np.nan
    return float(stats.spearmanr(pred, y).statistic)


def strategy(y: np.ndarray, pred: np.ndarray, day: np.ndarray, step: np.ndarray,
             h_bars: int, cost: np.ndarray) -> dict:
    """Non-overlapping illustrative strategy.

    Decisions only at origins with ``step % h_bars == 0`` (step = bar number
    within the day), so holds never overlap. Trade sign(pred) when |pred|
    exceeds the round-trip cost (same units as y), otherwise stay flat.
    """
    m = (step % h_bars) == 0
    yy, pp, cc, dd = y[m], pred[m], cost[m], np.asarray(day)[m]
    pos = np.where(np.abs(pp) > cc, np.sign(pp), 0.0)
    gross = pos * yy
    net = gross - np.abs(pos) * cc
    daily = pd.Series(net).groupby(dd).sum()
    n_tr = int(np.abs(pos).sum())
    sharpe = float(daily.mean() / daily.std() * np.sqrt(252)) if daily.std() > 0 else np.nan
    return {"n_trades": n_tr, "trade_frac": float(np.mean(pos != 0)) if len(pos) else np.nan,
            "gross_per_trade": float(gross.sum() / n_tr) if n_tr else np.nan,
            "net_per_trade": float(net.sum() / n_tr) if n_tr else np.nan,
            "net_total": float(net.sum()), "net_sharpe": sharpe}


def summarise(y: np.ndarray, pred: np.ndarray, day: np.ndarray, fold: np.ndarray) -> dict:
    stat, p, nd = dm_daily(y, pred, day)
    r2_f = pd.DataFrame({"y": y, "p": pred, "f": fold}).groupby("f").apply(
        lambda g: oos_r2(g.y.to_numpy(), g.p.to_numpy()), include_groups=False)
    return {"n": int(len(y)), "n_days": nd, "oos_r2": oos_r2(y, pred), "dm_stat": stat, "dm_p": p,
            "hit": hit_rate(y, pred), "ic": ic(y, pred),
            "folds": int(len(r2_f)), "pos_fold_frac": float(np.mean(r2_f > 0)) if len(r2_f) else np.nan}
