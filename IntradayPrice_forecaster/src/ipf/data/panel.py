"""Aligned price matrices on one clock grid, with fixed-contract access.

Every commodity is put on a common UTC grid of bar-end times (rows where at
least one commodity traded). For commodity c, slot s:

    price[c][t, s]   last traded close, forward-filled *within a roll regime*
    fresh[c][t, s]   slot printed volume in the bar ending at t
    regime[c][t]     number of rolls at or before t

Fixed-contract access is exact, with no back-adjustment: the contract held in slot
s at origin row i sits in slot ``s + regime[i] - regime[j]`` at any other row j.
If that slot is < 1 the contract has expired (NaN); if it is beyond the loaded
slots it is unknown (NaN).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ipf import config
from ipf.data import loader, rolls


@dataclass
class Commodity:
    name: str
    tz: str
    rule: str
    core_session: tuple[str, str]
    price: np.ndarray          # (T, S+1); column 0 unused so slot s is column s
    fresh: np.ndarray          # (T, S+1) bool
    volume: np.ndarray         # (T, S+1)
    vwap: np.ndarray           # (T, S+1) value/volume of the bar, NaN if no print
    high: np.ndarray
    low: np.ndarray
    open: np.ndarray           # bar open, NaN if no print
    ntrades: np.ndarray        # trades in the bar (0 if none)
    regime: np.ndarray         # (T,)
    roll_bars: list[pd.Timestamp]
    in_core: np.ndarray        # (T,) bool, bar inside the core session
    trade_date: np.ndarray     # (T,) python dates
    n_slots: int


@dataclass
class Panel:
    name: str
    bar_min: int
    index: pd.DatetimeIndex
    comms: dict[str, Commodity] = field(default_factory=dict)

    @property
    def T(self) -> int:
        return len(self.index)

    def rows_at(self, times: pd.DatetimeIndex) -> np.ndarray:
        """Row of each time in the grid, or -1 if that exact bar is absent."""
        return self.index.get_indexer(times)

    def shift_rows(self, minutes: int, rows: np.ndarray | None = None) -> np.ndarray:
        """Row holding t + minutes for each row t (exact clock time), else -1.

        Uses Timedelta arithmetic, never raw integers: pandas 3 indexes are in
        microseconds, not nanoseconds."""
        rows = np.arange(self.T) if rows is None else rows
        ok = rows >= 0
        out = np.full(len(rows), -1)
        out[ok] = self.rows_at(self.index[rows[ok]] + pd.Timedelta(minutes=minutes))
        return out

    def fixed(self, comm: str, slot: int, rows_at: np.ndarray, origin: np.ndarray | None = None,
              what: str = "price") -> np.ndarray:
        """Value at rows ``rows_at`` of the contract that is ``slot`` at ``origin`` rows.

        ``rows_at`` may contain -1 (missing); the result is NaN there.
        """
        c = self.comms[comm]
        mat = getattr(c, what)
        origin = np.arange(self.T) if origin is None else origin
        valid = rows_at >= 0
        r = np.where(valid, rows_at, 0)
        eff = slot + c.regime[origin] - c.regime[r]
        ok = valid & (eff >= 1) & (eff <= c.n_slots)
        out = np.full(len(origin), np.nan)
        out[ok] = mat[r[ok], eff[ok]]
        return out


def _ffill_within(values: np.ndarray, regime: np.ndarray) -> np.ndarray:
    df = pd.DataFrame(values)
    return df.groupby(regime).ffill().to_numpy()


def build_panel(panel: str, use_cache: bool = True) -> Panel:
    dc = config.data_cfg()
    raw = loader.load_panel(panel, use_cache=use_cache)
    bar_min = loader.bar_minutes(panel)
    index = loader.common_index(raw)
    P = Panel(panel, bar_min, index)
    S = dc["max_slot"]
    for name, df in raw.items():
        cc = dc["commodities"][name]
        rb = rolls.roll_bars(df, cc["expiry_rule"], cc["tz"])
        regime = rolls.roll_count(index, rb)
        d = df.reindex(index)
        mats = {}
        for f in ("close", "volume", "value", "high", "low", "open", "num_trds"):
            m = np.full((len(index), S + 1), np.nan)
            sub = d[f]
            for s in range(1, S + 1):
                if s in sub.columns:
                    m[:, s] = sub[s].to_numpy()
            mats[f] = m
        vol = np.nan_to_num(mats["volume"], nan=0.0)
        fresh = vol > 0
        close = np.where(fresh, mats["close"], np.nan)
        with np.errstate(invalid="ignore", divide="ignore"):
            vwap = np.where(fresh, mats["value"] / vol, np.nan)
        P.comms[name] = Commodity(
            name=name, tz=cc["tz"], rule=cc["expiry_rule"],
            core_session=tuple(cc["core_session"]),
            price=_ffill_within(close, regime),
            fresh=fresh, volume=vol, vwap=vwap,
            high=np.where(fresh, mats["high"], np.nan),
            low=np.where(fresh, mats["low"], np.nan),
            open=np.where(fresh, mats["open"], np.nan),
            ntrades=np.nan_to_num(mats["num_trds"], nan=0.0),
            regime=regime, roll_bars=rb,
            in_core=loader.in_session(index, cc["tz"], *cc["core_session"], bar_min),
            trade_date=np.asarray(rolls.trade_dates(index, cc["tz"], cc["expiry_rule"])),
            n_slots=S,
        )
    return P
