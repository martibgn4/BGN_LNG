"""Risk statistics on P&L vectors. Pure functions, no market data access.

Conventions (all reported as positive loss numbers, USD):
- VaR_a = -quantile(pnl, 1 - a) with numpy's ``quantile_method`` from config;
  'lower' at 99% over 250 days is the 3rd-worst day.
- ES_a  = -mean of the worst ceil(n * (1 - a)) P&L outcomes. Defined on the
  same order statistics as VaR, so ES_a >= VaR_a whenever a(ES) >= a(VaR)
  in tail count.
- Component ES = each part's mean P&L on the total's ES tail scenarios. These
  add up to total ES exactly, which VaR contributions on one scenario do not.
"""

from __future__ import annotations

import math
from statistics import NormalDist

import numpy as np
import pandas as pd


def var(pnl: np.ndarray, confidence: float, method: str) -> float:
    return float(-np.quantile(np.asarray(pnl, float), 1.0 - confidence, method=method))


def tail_count(n: int, confidence: float) -> int:
    return max(1, math.ceil(round(n * (1.0 - confidence), 9)))


def tail_index(pnl: np.ndarray, confidence: float) -> np.ndarray:
    pnl = np.asarray(pnl, float)
    return np.argsort(pnl, kind="stable")[:tail_count(len(pnl), confidence)]


def expected_shortfall(pnl: np.ndarray, confidence: float) -> float:
    pnl = np.asarray(pnl, float)
    return float(-pnl[tail_index(pnl, confidence)].mean())


def summary(pnl: np.ndarray, confidences: list[float], es_conf: float, method: str,
            horizon: int) -> dict:
    out = {"n_scenarios": int(len(pnl))}
    for a in confidences:
        v = var(pnl, a, method)
        out[f"VaR{a:.0%}_1d"] = v
        out[f"VaR{a:.0%}_{horizon}d"] = v * math.sqrt(horizon)
        # ES at the same level as each VaR, so ES >= VaR can be read off directly.
        out[f"ES{a:.0%}_1d"] = expected_shortfall(pnl, a)
    out[f"ES{es_conf:.1%}_1d"] = expected_shortfall(pnl, es_conf)
    out["worst_day"] = float(-np.min(pnl))
    return out


def standalone_table(pnl_by: pd.DataFrame, confidences: list[float], es_conf: float,
                     method: str) -> pd.DataFrame:
    """Standalone VaR/ES of each column and of their sum, plus diversification."""
    total = pnl_by.sum(axis=1).to_numpy()
    rows = {}
    for col in pnl_by.columns:
        x = pnl_by[col].to_numpy()
        rows[col] = {**{f"VaR{a:.0%}": var(x, a, method) for a in confidences},
                     f"ES{es_conf:.1%}": expected_shortfall(x, es_conf)}
    rows["TOTAL"] = {**{f"VaR{a:.0%}": var(total, a, method) for a in confidences},
                     f"ES{es_conf:.1%}": expected_shortfall(total, es_conf)}
    table = pd.DataFrame(rows).T
    parts = table.drop(index="TOTAL")
    table.loc["sum of standalone"] = parts.sum()
    table.loc["diversification"] = table.loc["TOTAL"] - table.loc["sum of standalone"]
    return table.round(2)   # a covered cargo's 1e-8 is float noise, not risk


def component_es(pnl_by: pd.DataFrame, es_conf: float) -> pd.Series:
    total = pnl_by.sum(axis=1).to_numpy()
    idx = tail_index(total, es_conf)
    contrib = -pnl_by.iloc[idx].mean()
    contrib["TOTAL"] = contrib.sum()
    return contrib


def delta_normal_var(deltas: pd.Series, level_changes: pd.DataFrame, confidence: float) -> float:
    """Parametric cross-check: z * sqrt(d' S d) on absolute level changes, zero mean."""
    d = deltas.reindex(level_changes.columns).fillna(0.0).to_numpy()
    cov = np.cov(level_changes.to_numpy(), rowvar=False)
    sigma = math.sqrt(max(float(d @ np.atleast_2d(cov) @ d), 0.0))
    return NormalDist().inv_cdf(confidence) * sigma


def kupiec_pof(exceptions: int, n: int, confidence: float) -> float:
    """Kupiec proportion-of-failures likelihood ratio p-value (chi-square, 1 dof)."""
    p = 1.0 - confidence
    x = exceptions
    phat = x / n
    log_null = (n - x) * math.log(1.0 - p) + x * math.log(p)
    log_alt = ((n - x) * math.log(1.0 - phat) if x < n else 0.0) + (x * math.log(phat) if x > 0 else 0.0)
    lr = max(-2.0 * (log_null - log_alt), 0.0)
    return math.erfc(math.sqrt(lr / 2.0))


def backtest(pnl: pd.Series, window: int, test_days: int, confidence: float, method: str,
             green_max: int, yellow_max: int) -> tuple[dict, pd.DataFrame]:
    """Rolling VaR on the preceding ``window`` days vs the next day's P&L.

    Hypothetical P&L of the CURRENT static book, so it tests the factor model
    and the window, not the desk's realised P&L.
    """
    values = pnl.to_numpy(float)
    n_avail = len(values) - window
    if n_avail <= 0:
        return {"status": f"not enough history: {len(values)} days for a {window}-day window"}, pd.DataFrame()
    start = len(values) - min(test_days, n_avail)
    rows = []
    for i in range(start, len(values)):
        v = var(values[i - window:i], confidence, method)
        rows.append({"date": pnl.index[i], "pnl": values[i], "var": v, "exception": values[i] < -v})
    detail = pd.DataFrame(rows).set_index("date")
    x, n = int(detail["exception"].sum()), len(detail)
    zone = "green" if x <= green_max else "yellow" if x <= yellow_max else "red"
    return {"days": n, "exceptions": x, "expected": n * (1.0 - confidence),
            "kupiec_p": kupiec_pof(x, n, confidence), "zone": zone}, detail
