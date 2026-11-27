"""Forward changes on fixed contracts.

label "close": y(t) = value(t + h) - value(t), contracts as held at t.
label "exec":  y(t) = value(t + b + h) - value(t + b), b = one bar, contracts
               as held at t. This is what a trader who sees bar t, then needs one
               bar to act, can actually earn. It strips out the bid-ask bounce.

A target is valid only when:
  * every leg printed at the entry bar (no stale last trade),
  * entry and exit bars both lie inside the core session of every leg and on
    the same trade date of every leg (so no overnight window),
  * the exit bar exists at exactly entry + h on the grid,
  * no leg's contract has expired by the exit.
"""
from __future__ import annotations

import numpy as np

from ipf.data.panel import Panel
from ipf.instruments import Instrument


def entry_exit_rows(P: Panel, horizon_min: int, label: str) -> tuple[np.ndarray, np.ndarray]:
    rows = np.arange(P.T)
    if label == "close":
        entry = rows
    elif label == "exec":
        entry = P.shift_rows(P.bar_min)
    else:
        raise ValueError(label)
    return entry, P.shift_rows(horizon_min, entry)


def target(P: Panel, ins: Instrument, horizon_min: int, label: str = "close") -> np.ndarray:
    origin = np.arange(P.T)
    entry, exit_ = entry_exit_rows(P, horizon_min, label)
    v_in = ins.value_at(P, entry, origin)
    v_out = ins.value_at(P, exit_, origin)
    y = v_out - v_in

    valid = (entry >= 0) & (exit_ >= 0)
    valid &= ins.fresh(P, entry)
    core = ins.in_core(P)
    e = np.where(entry >= 0, entry, 0)
    x = np.where(exit_ >= 0, exit_, 0)
    valid &= core & core[e] & core[x]          # origin, entry and exit all in session
    for c in ins.commodities:
        td = P.comms[c].trade_date
        valid &= td[e] == td[x]
    y = np.where(valid & np.isfinite(y), y, np.nan)
    return y


def origin_mask(P: Panel, ins: Instrument) -> np.ndarray:
    """Origins at which a forecast is made: core session, all legs fresh now."""
    return ins.in_core(P) & ins.fresh(P)
