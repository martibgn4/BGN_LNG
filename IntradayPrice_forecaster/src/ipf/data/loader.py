"""Read the Bloomberg intraday CSVs and stitch the 30-minute and 10-minute files.

Conventions (checked against the raw files on 2026-10-22):

* Raw timestamps are bar *start* times with a UTC offset. We re-index every bar
  to its *end* time in UTC, the moment its close is known. A feature at index t
  therefore never contains information from after t.
* Columns are ``"<ROOT><slot> Comdty/<field>"`` on Bloomberg generics, which
  roll to the next contract at the session open after expiry (see rolls.py).
* In the overlap weeks the 10-minute bars aggregate exactly to the 30-minute
  bars, so the panels are: p10 = 10-minute file as is; p30 = 30-minute file up
  to the first 10-minute bar, then the 10-minute file resampled to 30 minutes.

A panel is a DataFrame indexed by bar-end UTC time with MultiIndex columns
(field, slot), fields = open, high, low, close, volume, num_trds, value.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from ipf import config

FIELDS = ["open", "high", "low", "close", "volume", "num_trds", "value"]
_COL = re.compile(r"^([A-Z]+?)(\d+) Comdty/(\w+)$")


def read_raw(path: Path, root: str, max_slot: int) -> pd.DataFrame:
    """Raw file -> bar-start UTC index, (field, slot) columns."""
    df = pd.read_csv(path, index_col=0)
    df.index = pd.to_datetime(df.index, utc=True)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    cols = {}
    for c in df.columns:
        m = _COL.match(c)
        if not m or m.group(1) != root or m.group(3) not in FIELDS:
            continue
        slot = int(m.group(2))
        if slot <= max_slot:
            cols[c] = (m.group(3), slot)
    out = df[list(cols)].astype(float)
    out.columns = pd.MultiIndex.from_tuples(list(cols.values()), names=["field", "slot"])
    return out.sort_index(axis=1)


def resample_bars(raw: pd.DataFrame, minutes: int) -> pd.DataFrame:
    """Aggregate finer bars (bar-start index) into ``minutes`` bars on a clock grid."""
    key = raw.index.floor(f"{minutes}min")
    g = raw.groupby(key)
    parts = {}
    for field, how in [("open", "first"), ("high", "max"), ("low", "min"), ("close", "last")]:
        parts[field] = getattr(g[[c for c in raw.columns if c[0] == field]], how)()
    for field in ("volume", "num_trds", "value"):
        parts[field] = g[[c for c in raw.columns if c[0] == field]].sum(min_count=1)
    out = pd.concat(parts.values(), axis=1)
    out.columns = pd.MultiIndex.from_tuples(out.columns, names=["field", "slot"])
    return out.sort_index(axis=1)


def _finish(bars_start: pd.DataFrame, minutes: int) -> pd.DataFrame:
    """Bar-start -> bar-end index; keep only bars where some slot traded."""
    out = bars_start.copy()
    out.index = out.index + pd.Timedelta(minutes=minutes)
    out.index.name = "t"
    vol = out["volume"].fillna(0.0)
    out = out[(vol > 0).any(axis=1)]
    # Volume/trade counts of a bar with no print are zero, not missing.
    for f in ("volume", "num_trds", "value"):
        out[f] = out[f].fillna(0.0).to_numpy()
    return out


def load_commodity(name: str, panel: str) -> pd.DataFrame:
    dc = config.data_cfg()
    c = dc["commodities"][name]
    raw_dir = Path(dc["raw_dir"])
    r10 = read_raw(raw_dir / c["file_10m"], c["root"], dc["max_slot"])
    if panel == "p10":
        return _finish(r10, 10)
    if panel != "p30":
        raise ValueError(panel)
    r30 = read_raw(raw_dir / c["file_30m"], c["root"], dc["max_slot"])
    first10 = r10.index.min()
    early = r30[r30.index < first10.floor("30min")]
    late = resample_bars(r10, 30)
    both = pd.concat([early, late]).sort_index()
    both = both[~both.index.duplicated(keep="last")]
    # Columns differ slightly between files (35 vs 36 slots); align.
    return _finish(both, 30)


def load_panel(panel: str, use_cache: bool = True) -> dict[str, pd.DataFrame]:
    """All commodities for one panel, cached as parquet."""
    out = {}
    for name in config.data_cfg()["commodities"]:
        path = config.cache_dir() / f"{panel}_{name}.parquet"
        if use_cache and path.exists():
            df = pd.read_parquet(path)
            df.columns = pd.MultiIndex.from_tuples(
                [(f, int(s)) for f, s in df.columns], names=["field", "slot"]
            )
        else:
            df = load_commodity(name, panel)
            flat = df.copy()
            flat.columns = pd.MultiIndex.from_tuples(
                [(f, str(s)) for f, s in df.columns], names=["field", "slot"]
            )
            flat.to_parquet(path)
        out[name] = df
    return out


def common_index(panel: dict[str, pd.DataFrame]) -> pd.DatetimeIndex:
    idx = None
    for df in panel.values():
        idx = df.index if idx is None else idx.union(df.index)
    return idx


def last_price(df: pd.DataFrame, slot: int, index: pd.DatetimeIndex) -> pd.Series:
    """Last traded close of a slot, as known at each t in ``index`` (forward-filled)."""
    s = df["close"][slot].dropna()
    return s.reindex(s.index.union(index)).ffill().reindex(index)


def fresh(df: pd.DataFrame, slot: int, index: pd.DatetimeIndex) -> pd.Series:
    """True where the slot printed volume in the bar ending at t."""
    v = df["volume"][slot].reindex(index).fillna(0.0)
    return v > 0


def bar_minutes(panel: str) -> int:
    return int(config.experiment_cfg()["panels"][panel]["bar_minutes"])


def local_time(index: pd.DatetimeIndex, tz: str) -> pd.DatetimeIndex:
    return index.tz_convert(tz)


def in_session(index: pd.DatetimeIndex, tz: str, start: str, end: str, bar_min: int) -> np.ndarray:
    """Bar lies wholly inside [start, end] local time (bar-end index)."""
    loc = index.tz_convert(tz)
    mins_end = loc.hour * 60 + loc.minute
    h0, m0 = map(int, start.split(":"))
    h1, m1 = map(int, end.split(":"))
    lo, hi = h0 * 60 + m0 + bar_min, h1 * 60 + m1
    return np.asarray((mins_end >= lo) & (mins_end <= hi))
