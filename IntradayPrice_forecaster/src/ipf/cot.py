"""COT positioning signals and daily fixed-contract returns (D-021).

Every signal row is one report (as-of date). Its entry date is the first trading
day after the release (HH, Brent: as-of + 3 days; TTF: as-of + 5 days), and the
targets start at that day's settle, so no target uses a price known before the
report was public.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ipf import config
from ipf.data import rolls

MARKETS = {  # market: (front, second, expiry rule, release lag in calendar days)
    "HH": ("NG1", "NG2", "nymex_ng", 3),
    "Brent": ("CO1", "CO2", "ice_brent", 3),
    "TTF": ("TZT1", "TZT2", "ttf", 5),
}
SIGNALS = ["mm_lvl", "mm_chg", "mm_chg4", "pm_lvl", "pm_chg", "sd_lvl"]
SEARCH_END = pd.Timestamp("2024-01-01")
CONFIRM_END = pd.Timestamp("2025-10-01")
WIN, MIN_WIN = 156, 52


def load():
    d = config.cache_dir() / "cot"
    return pd.read_parquet(d / "cot_weekly.parquet"), pd.read_parquet(d / "futures_daily.parquet")


def roll_days(g1: pd.Series, g2: pd.Series, rule: str) -> pd.DatetimeIndex:
    """First day on the new front: within +-3 trading days of the rule date, the day where
    G1_t is closest to G2_{t-1} relative to G1_{t-1}."""
    idx = g1.dropna().index
    l1, l2 = np.log(g1.reindex(idx)), np.log(g2.reindex(idx))
    months = pd.period_range(idx[0].to_period("M"), (idx[-1] + pd.offsets.MonthEnd(3)).to_period("M"), freq="M")
    out = []
    for m in months:
        e = pd.Timestamp(rolls.expiry(m, rule))
        p = idx.searchsorted(e, side="right")          # first trading day after the rule expiry
        if p <= 3 or p >= len(idx) - 3:
            continue
        cand = range(p - 3, p + 4)
        score = [abs(l1.iloc[k] - l2.iloc[k - 1]) - abs(l1.iloc[k] - l1.iloc[k - 1]) for k in cand]
        if np.all(~np.isfinite(score)):
            continue
        out.append(idx[list(cand)[int(np.nanargmin(score))]])
    return pd.DatetimeIndex(sorted(set(out)))


def front_returns(fut: pd.DataFrame, market: str) -> tuple[pd.Series, pd.DatetimeIndex]:
    a, b, rule, _ = MARKETS[market]
    g1, g2 = fut[a].dropna(), fut[b]
    rd = roll_days(g1, g2, rule)
    l1, l2 = np.log(g1), np.log(g2.reindex(g1.index))
    r = l1 - l1.shift(1)
    on_roll = r.index.isin(rd)
    r[on_roll] = (l1 - l2.shift(1))[on_roll]
    return r.dropna(), rd


def positions(cot: pd.DataFrame, market: str) -> pd.DataFrame:
    c = cot[[k for k in cot.columns if k.startswith(market + "_")]].copy()
    c.columns = [k[len(market) + 1:] for k in c.columns]
    c = c.dropna(subset=["mm_net"])
    if market == "TTF":
        c["oi"] = c[["mm_long", "pm_long", "sd_long", "or_long", "eu_long"]].sum(axis=1)
    return c


def _z(x: pd.Series) -> pd.Series:
    m = x.rolling(WIN, min_periods=MIN_WIN).mean()
    s = x.rolling(WIN, min_periods=MIN_WIN).std()
    return (x - m) / s


def _scaled(x: pd.Series) -> pd.Series:
    return x / x.rolling(WIN, min_periods=MIN_WIN).std()


def signals(c: pd.DataFrame) -> pd.DataFrame:
    """Trailing-window signals; row w uses reports up to and including w."""
    mm, pm, sd = c.mm_net / c.oi, c.pm_net / c.oi, c.sd_net / c.oi
    return pd.DataFrame({"mm_lvl": _z(mm), "mm_chg": _scaled(mm.diff()), "mm_chg4": _scaled(mm.diff(4)),
                         "pm_lvl": _z(pm), "pm_chg": _scaled(pm.diff()), "sd_lvl": _z(sd)}, index=c.index)


def panel(cot: pd.DataFrame, fut: pd.DataFrame, market: str, extra_lag: int = 0) -> pd.DataFrame:
    """One row per report: signals, entry date, T0 / T1 / T5 returns, period."""
    r, _ = front_returns(fut, market)
    lag = MARKETS[market][3] + extra_lag
    s = signals(positions(cot, market))
    days = r.index
    pos = days.searchsorted(s.index + pd.Timedelta(days=lag), side="right")   # first trading day after release
    ok = pos + 5 < len(days)
    s, pos = s[ok], pos[ok]
    cr = np.r_[0.0, np.cumsum(r.to_numpy())]                                   # cr[k+1] = sum r[0..k]
    s = s.assign(entry=days[pos],
                 T0=r.to_numpy()[pos],
                 T1=cr[pos + 2] - cr[pos + 1],
                 T5=cr[pos + 6] - cr[pos + 1])
    s["period"] = np.where(s.entry < SEARCH_END, "search", np.where(s.entry < CONFIRM_END, "confirm", "unused"))
    return s
