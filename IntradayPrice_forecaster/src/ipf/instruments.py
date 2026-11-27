"""Outrights and spreads as functions of fixed-contract leg prices.

value_at(rows_at, origin) is the instrument's value at rows ``rows_at`` for the
contracts held at ``origin``: log price for outrights, price difference for
calendars, log ratio for cross-commodity spreads. Every change in value over a
window is therefore a change on fixed contracts.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ipf import config
from ipf.data.panel import Panel


@dataclass(frozen=True)
class Instrument:
    name: str
    kind: str                         # outright | calendar | ratio
    legs: tuple[tuple[str, int], ...]

    @property
    def commodities(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(c for c, _ in self.legs))

    @property
    def cost_key(self) -> str:
        return "ratio_bps" if self.kind == "ratio" else self.legs[0][0]

    def value_at(self, P: Panel, rows_at: np.ndarray, origin: np.ndarray | None = None) -> np.ndarray:
        px = [P.fixed(c, s, rows_at, origin) for c, s in self.legs]
        if self.kind == "outright":
            return np.log(px[0])
        if self.kind == "calendar":
            return px[0] - px[1]
        if self.kind == "ratio":
            return np.log(px[0]) - np.log(px[1])
        raise ValueError(self.kind)

    def value(self, P: Panel) -> np.ndarray:
        rows = np.arange(P.T)
        return self.value_at(P, rows, rows)

    def fresh(self, P: Panel, rows: np.ndarray | None = None) -> np.ndarray:
        """Every leg printed in the bar (contract as held at that same bar)."""
        rows = np.arange(P.T) if rows is None else rows
        ok = rows >= 0
        r = np.where(ok, rows, 0)
        out = ok.copy()
        for c, s in self.legs:
            out &= P.comms[c].fresh[r, s]
        return out

    def in_core(self, P: Panel) -> np.ndarray:
        out = np.ones(P.T, dtype=bool)
        for c in self.commodities:
            out &= P.comms[c].in_core
        return out


def all_instruments(kinds: tuple[str, ...] = ("outright", "calendar", "ratio")) -> list[Instrument]:
    cfg = config.instruments_cfg()
    out = []
    for kind in kinds:
        for spec in cfg.get(kind, []):
            out.append(Instrument(spec["name"], kind, tuple((c, int(s)) for c, s in spec["legs"])))
    return out


def get(name: str) -> Instrument:
    for ins in all_instruments():
        if ins.name == name:
            return ins
    raise KeyError(name)
