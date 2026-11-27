"""Market state and historical scenarios.

Two things come out of here:

1. ``levels``: today's level of every risk factor the book needs.
2. ``shocks``: one row per historical scenario day, one column per factor.

Tenor mapping (constant maturity). Factor ``TTF|2027-03`` is 5 months ahead of
an October 2026 as-of date, so on scenario day t it takes the return of the
contract that was 5 months ahead of t's month - computed on that SAME contract
from t-1 to t. A curve therefore never carries a roll jump, and a factor sees
the dynamics of its own point on the curve, not of a fixed calendar contract
that was years from delivery in the scenario window.

When that contract has no return on day t (JKM month M expires mid M-1, Spark
stops at M+14), the nearest tenor is used instead: up to
``max_forward_fallback`` further out first, then stepping back in. Every
substitution is counted in the coverage table; a factor with no usable tenor at
all gets a zero shock that day and is counted as missing.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from varengine.book import parse_factor
from varengine.config import ConfigError, get


class MarketDataError(RuntimeError):
    pass


def _ord(p: pd.Period) -> int:
    return p.year * 12 + p.month - 1


@dataclass
class Curve:
    name: str
    shock: str                 # log | abs
    wide: pd.DataFrame         # calendar x delivery-month Period, NaN outside each contract's life
    returns: np.ndarray        # same shape; row i = move from row i-1 to row i (row 0 NaN)
    first_ord: int             # ordinal of wide.columns[0]


def _returns(values: np.ndarray, shock: str) -> np.ndarray:
    out = np.full_like(values, np.nan, dtype=float)
    prev, cur = values[:-1], values[1:]
    if shock == "log":
        with np.errstate(divide="ignore", invalid="ignore"):
            out[1:] = np.log(cur / prev)
        out[1:][~((cur > 0) & (prev > 0))] = np.nan
    elif shock == "abs":
        out[1:] = cur - prev
    else:
        raise ConfigError(f"unknown shock type {shock!r}")
    return out


def _align(long: pd.DataFrame, calendar: pd.DatetimeIndex, ffill_limit: int) -> pd.DataFrame:
    """Pivot to calendar x month, carry each contract across short gaps only
    within its own observed life, so an expired contract never prints flat."""
    wide = long.pivot_table(index="date", columns="delivery_month", values="price", aggfunc="last")
    wide.columns = pd.PeriodIndex(wide.columns, freq="M")
    full_index = wide.index.union(calendar)
    first_seen = wide.apply(pd.Series.first_valid_index)
    last_seen = wide.apply(pd.Series.last_valid_index)
    # A contract still printing on the series' last day is live, not expired:
    # let it carry forward to the end of the calendar (e.g. JKM/HH settle after
    # the TTF as-of date is already in).
    last_seen[last_seen == wide.index.max()] = full_index.max()
    wide = wide.reindex(full_index).ffill(limit=ffill_limit)
    for col in wide.columns:
        alive = (wide.index >= first_seen[col]) & (wide.index <= last_seen[col])
        wide.loc[~alive, col] = np.nan
    wide = wide.reindex(calendar)
    months = pd.period_range(wide.columns.min(), wide.columns.max(), freq="M")
    return wide.reindex(columns=months).sort_index()


class MarketData:
    def __init__(self, frames: dict[str, pd.DataFrame], market_cfg: dict, asof: pd.Timestamp):
        self.cfg = market_cfg
        hist = get(market_cfg, "history")
        cal_curve = get(hist, "calendar_curve")
        start = pd.Timestamp(get(hist, "start"))
        cal = frames[cal_curve]["date"]
        calendar = pd.DatetimeIndex(sorted(cal[(cal >= start) & (cal <= asof)].unique()))
        if calendar.empty:
            raise MarketDataError(f"no {cal_curve} dates between {start.date()} and {asof.date()}")
        self.calendar = calendar
        self.asof = calendar[-1]
        ffill = int(get(hist, "ffill_limit_days"))
        self.max_forward_fallback = int(get(market_cfg, "tenor_mapping", "max_forward_fallback"))

        # Last date each series actually printed on or before the as-of date;
        # anything earlier than the calendar's as-of means carried-forward levels.
        self.last_print = {name: f.loc[f["date"] <= self.asof, "date"].max() for name, f in frames.items()}

        self.curves: dict[str, Curve] = {}
        for name, ccfg in get(market_cfg, "curves").items():
            if name not in frames:
                continue
            wide = _align(frames[name], calendar, ffill)
            shock = get(ccfg, "shock")
            self.curves[name] = Curve(name, shock, wide, _returns(wide.to_numpy(float), shock),
                                      _ord(wide.columns[0]))
        self.scalars: dict[str, tuple[str, pd.Series]] = {}
        for name, scfg in get(market_cfg, "scalars").items():
            if name not in frames:
                continue
            s = frames[name].set_index("date")["price"]
            s = s.reindex(s.index.union(calendar)).ffill(limit=ffill).reindex(calendar)
            self.scalars[name] = (get(scfg, "shock"), s)

    # ------------------------------------------------------------------ levels
    def shock_type(self, factor: str) -> str:
        curve, _ = parse_factor(factor)
        if curve in self.curves:
            return self.curves[curve].shock
        if curve in self.scalars:
            return self.scalars[curve][0]
        raise MarketDataError(f"no market data loaded for factor {factor}")

    def levels(self, factors: list[str], date: pd.Timestamp | None = None) -> pd.Series:
        date = self.asof if date is None else date
        out, missing = {}, []
        for f in factors:
            curve, month = parse_factor(f)
            if month is None:
                value = self.scalars[curve][1].get(date, np.nan)
            else:
                wide = self.curves[curve].wide
                value = wide.at[date, month] if month in wide.columns else np.nan
            if pd.isna(value):
                missing.append(f)
            out[f] = float(value)
        if missing:
            raise MarketDataError(f"no level on {date.date()} for {missing}")
        return pd.Series(out)

    # ------------------------------------------------------------------ shocks
    def _tenor_order(self, k: int) -> list[int]:
        forward = list(range(k, k + self.max_forward_fallback + 1))
        backward = list(range(k - 1, -1, -1))
        return forward + backward

    def shocks(self, factors: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Scenario shocks (calendar[1:] x factors) and the tenor each one used.

        ``tenor_used`` holds the months-ahead actually used, NaN where no tenor
        had a return (that shock is set to zero).
        """
        dates = self.calendar[1:]
        date_ords = np.array([_ord(pd.Period(d, freq="M")) for d in dates])
        asof_ord = _ord(pd.Period(self.asof, freq="M"))
        shocks, used = {}, {}
        for f in factors:
            curve, month = parse_factor(f)
            if month is None:
                kind, s = self.scalars[curve]
                r = _returns(s.to_numpy(float), kind)[1:]
                used[f] = np.where(np.isnan(r), np.nan, 0.0)
                shocks[f] = np.nan_to_num(r, nan=0.0)
                continue
            c = self.curves[curve]
            k = _ord(month) - asof_ord
            if k < 0:
                raise MarketDataError(f"{f} is before the as-of month {self.asof:%Y-%m}")
            r_out = np.full(len(dates), np.nan)
            k_out = np.full(len(dates), np.nan)
            ncols = c.returns.shape[1]
            rows = np.arange(1, len(self.calendar))
            for tenor in self._tenor_order(k):
                todo = np.isnan(r_out)
                if not todo.any():
                    break
                cols = date_ords + tenor - c.first_ord
                ok = todo & (cols >= 0) & (cols < ncols)
                vals = np.full(len(dates), np.nan)
                vals[ok] = c.returns[rows[ok], cols[ok]]
                fill = ok & ~np.isnan(vals)
                r_out[fill] = vals[fill]
                k_out[fill] = tenor
            shocks[f] = np.nan_to_num(r_out, nan=0.0)
            used[f] = k_out
        return pd.DataFrame(shocks, index=dates), pd.DataFrame(used, index=dates)

    def target_tenor(self, factor: str) -> int:
        _, month = parse_factor(factor)
        return 0 if month is None else _ord(month) - _ord(pd.Period(self.asof, freq="M"))


def apply_shocks(levels: pd.Series, shocks: pd.DataFrame, shock_types: dict[str, str]) -> dict:
    """Shocked level arrays per factor: L*exp(r) for log factors, L+d for abs."""
    out = {}
    for f, base in levels.items():
        s = shocks[f].to_numpy(float)
        out[f] = base * np.exp(s) if shock_types[f] == "log" else base + s
    return out
