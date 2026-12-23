"""Roll times of the Bloomberg generic slots.

The generic ``<ROOT>k`` moves to the next contract at the first session after
the front expires. We find that bar from the data: at the true roll, *every*
fresh slot k prints near where slot k+1 last traded. A big outright move shifts
only the level, not the slot alignment, so the multi-slot score separates the
two. The search is confined to a window around the exchange-rule expiry, and
the result is cross-checked against the rule (tests/test_rolls.py).

Holidays are hard-coded for the sample period only (Oct 2025 - Dec 2026) and
are used only to place the search window; the data decides the bar.
"""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd

UK_HOLIDAYS = {
    "2025-12-25", "2025-12-26", "2026-01-01", "2026-04-03", "2026-04-06",
    "2026-05-04", "2026-05-25", "2026-08-31", "2026-12-25", "2026-12-28",
}
US_HOLIDAYS = {
    "2025-11-27", "2025-12-25", "2026-01-01", "2026-01-19", "2026-02-16",
    "2026-04-03", "2026-05-25", "2026-06-19", "2026-07-03", "2026-09-07",
    "2026-11-26", "2026-12-25",
}


def _is_bday(d: dt.date, hol: set[str]) -> bool:
    return d.weekday() < 5 and d.isoformat() not in hol


def _shift_bdays(d: dt.date, n: int, hol: set[str]) -> dt.date:
    step = 1 if n > 0 else -1
    while n != 0:
        d += dt.timedelta(days=step)
        if _is_bday(d, hol):
            n -= step
    return d


def expiry(delivery: pd.Period, rule: str) -> dt.date:
    """Last trading day of the contract delivering in month ``delivery``."""
    first = delivery.start_time.date()
    if rule == "ttf":            # two UK business days before delivery month
        return _shift_bdays(first, -2, UK_HOLIDAYS)
    if rule == "nymex_ng":       # three US business days before delivery month
        return _shift_bdays(first, -3, US_HOLIDAYS)
    if rule == "ice_brent":      # last UK business day of the 2nd month before
        last = (delivery - 1).start_time.date() - dt.timedelta(days=1)
        while not _is_bday(last, UK_HOLIDAYS):
            last -= dt.timedelta(days=1)
        return last
    raise ValueError(rule)


def rule_expiries(rule: str, start: pd.Timestamp, end: pd.Timestamp) -> list[dt.date]:
    months = pd.period_range(start.tz_localize(None).to_period("M") - 2,
                             end.tz_localize(None).to_period("M") + 4, freq="M")
    exps = sorted(expiry(m, rule) for m in months)
    return [e for e in exps if start.date() - dt.timedelta(days=5) <= e <= end.date()]


def shift_score(df: pd.DataFrame, t: pd.Timestamp, n_slots: int = 6) -> tuple[float, int]:
    """Ratio of 'slot k now vs slot k+1 before' to 'slot k now vs slot k before'.

    Uses only slots that printed in bar t, against their own last print before t.
    Returns (score, n_slots_used); score << 1 means the slots shifted by one.
    """
    close = df["close"]
    vol = df["volume"]
    pos = df.index.get_loc(t)
    if pos == 0:
        return np.nan, 0
    prev = close.iloc[:pos].ffill().iloc[-1]
    e_shift, e_stay, n = [], [], 0
    for k in range(1, n_slots + 1):
        if k + 1 not in close.columns or vol.at[t, k] <= 0:
            continue
        now, p_same, p_next = close.at[t, k], prev.get(k), prev.get(k + 1)
        if not (np.isfinite(now) and np.isfinite(p_same) and np.isfinite(p_next)):
            continue
        e_shift.append(abs(now - p_next))
        e_stay.append(abs(now - p_same))
        n += 1
    if n == 0:
        return np.nan, 0
    return float(np.median(e_shift) / (np.median(e_stay) + 1e-12)), n


# Hours added to local time to get the exchange trade date. NYMEX's evening
# session (18:00 ET) belongs to the next trade date.
TRADE_DATE_OFFSET_H = {"nymex_ng": 6, "ttf": 0, "ice_brent": 0}


def trade_dates(index: pd.DatetimeIndex, tz: str, rule: str) -> pd.Index:
    """Exchange trade date of each bar (bar-end index, so step back one minute)."""
    loc = (index - pd.Timedelta(minutes=1)).tz_convert(tz)
    return (loc + pd.Timedelta(hours=TRADE_DATE_OFFSET_H[rule])).date


def session_opens(index: pd.DatetimeIndex, tz: str, rule: str) -> pd.DatetimeIndex:
    td = pd.Series(trade_dates(index, tz, rule), index=index)
    return pd.DatetimeIndex(td.index[td.ne(td.shift())])


def detect_rolls(df: pd.DataFrame, rule: str, tz: str, thin_frac: float = 0.2) -> pd.DataFrame:
    """One row per expiry: rule roll bar, volume-detected roll bar, and which is used.

    Detector: liquidity migrates out of the expiring front, so session volume of
    slot 1 is below slot 2 in the last sessions before expiry and above it after
    the roll. The roll bar is the first bar of the session that follows the last
    non-thin session with v1 < v2. Thin sessions (Sunday evenings, holidays:
    total v1+v2 under ``thin_frac`` of the median session) carry no vote.
    This was checked by eye against prices on 2026-10-22 (docs/modelling_log.md
    D-003); the price-shape score is reported as a diagnostic only, because a
    parallel move of one month-spread mimics a roll on a uniform curve.
    """
    td = pd.Series(trade_dates(df.index, tz, rule), index=df.index)
    v = df["volume"][[1, 2]].groupby(td.values).sum()
    tot = v.sum(axis=1)
    thin = tot < thin_frac * tot.median()
    first_bar = pd.Series(df.index, index=td.values).groupby(level=0).first()
    sessions = list(v.index)

    rows = []
    for e in rule_expiries(rule, df.index.min(), df.index.max()):
        after = [d for d in sessions if d > e]
        if not after:
            continue
        rule_bar = first_bar[after[0]]
        window = [d for d in sessions if e - dt.timedelta(days=6) <= d <= e + dt.timedelta(days=6)]
        detected = None
        for i, d in enumerate(window[:-1]):
            if thin[d] or v.at[d, 1] >= v.at[d, 2]:
                continue
            nxt = [x for x in window[i + 1:] if not thin[x]]
            if nxt and v.at[nxt[0], 1] > v.at[nxt[0], 2]:
                detected = first_bar[window[i + 1]]
        score = shift_score(df, detected)[0] if detected is not None else np.nan
        rows.append({"rule_expiry": e, "rule_bar": rule_bar, "detected_bar": detected,
                     "shift_score": score,
                     "roll_bar": detected if detected is not None else rule_bar,
                     "source": "volume" if detected is not None else "rule",
                     "agrees_with_rule": detected == rule_bar})
    return pd.DataFrame(rows)


def roll_bars(df: pd.DataFrame, rule: str, tz: str) -> list[pd.Timestamp]:
    return list(detect_rolls(df, rule, tz)["roll_bar"])


def roll_count(index: pd.DatetimeIndex, roll_bars: list[pd.Timestamp]) -> np.ndarray:
    """Number of rolls at or before each t. Two times hold the same contracts in
    every slot iff their counts are equal."""
    rb = pd.DatetimeIndex(roll_bars).sort_values().as_unit(index.unit)
    return np.searchsorted(rb.asi8, index.asi8, side="right")
