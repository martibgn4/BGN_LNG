"""Neighbour block: a forward-based neighbour price index that anchors Germany's net-import curve.

Index definition (mirrors SMARD's 'DE/LU neighbours' price, an equal-weight mean of 11 zones, which I
checked to 0.01 EUR/MWh against the 11 zone series):
    FR, NL, AT, CH, BE, CZ, PL, DK1, DK2, NO2, SE4, each weight 1/11.
Zones without a usable Bloomberg forward use a stated proxy:
    BE -> mean(FR, NL); PL -> CZ; DK2 -> DK1; NO2, SE4 -> EEX Nordic system price.
So the effective weights are FR 1.5, NL 1.5, AT 1, CH 1, CZ 2, DK1 2, Nordic 2 (sum 11).

Contracts (base load, all checked with //blp/instruments and a reference request on 2026-11-18):
    FR  FAC / FAB / FAA (EEX, cached in futures_settlements)
    NL  DFP month (EEX 'Dutch Power Bsl M'), JQR year (EEX 'Dutch Power Baseload Year'); no NL quarter found
    AT  UTD / UTE / UTI   (EEX 'Baseload, Phelix-AT Monthly/Quarterly/Yearly')
    CH  JUY / JUT / JUW   (EEX 'Swiss Power Base Month/Quarter/Year')
    CZ  PCB..M / ..Q / ..Y (PXE via EEX, 'Czech Base Load M/Q/Y')
    DK1 RAR / RUE / RUL   (EEX Danish DK1 Power Base Month/Quarter/Year)
    Nordic JIY / JIT / JIW (EEX Nordic System Price Month/Quarter/Year)
For a delivery month, each zone uses its month contract if settled, else the quarter, else the year.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import data_bloomberg as bb

RAW = bb.RAW
ZONES = {   # zone -> {kind: (root, suffix-style)}; suffix-style None = <root><code><y>, "pxe" = <root><code><y><M|Q|Y>
    "nl": {"M": ("DFP", None), "Y": ("JQR", None)},
    "at": {"M": ("UTD", None), "Q": ("UTE", None), "Y": ("UTI", None)},
    "ch": {"M": ("JUY", None), "Q": ("JUT", None), "Y": ("JUW", None)},
    "cz": {"M": ("PCB", "pxe"), "Q": ("PCB", "pxe"), "Y": ("PCB", "pxe")},
    "dk1": {"M": ("RAR", None), "Q": ("RUE", None), "Y": ("RUL", None)},
    "nordic": {"M": ("JIY", None), "Q": ("JIT", None), "Y": ("JIW", None)},
}
FR_SERIES = {"M": "fr_base_m", "Q": "fr_base_q", "Y": "fr_base_y"}
WEIGHTS = {"fr": 1.5, "nl": 1.5, "at": 1.0, "ch": 1.0, "cz": 2.0, "dk1": 2.0, "nordic": 2.0}
PERIODS = {"M": pd.period_range("2022-12", "2027-12", freq="M"),
           "Q": pd.period_range("2022Q4", "2027Q4", freq="Q"),
           "Y": pd.period_range("2023", "2029", freq="Y")}


def _candidates(root: str, kind: str, style) -> pd.DataFrame:
    rows = []
    for p in PERIODS[kind]:
        c = bb._codes(kind, p)
        yy, y = f"{p.year % 100:02d}", str(p.year % 10)
        sfx = kind if style == "pxe" else ""
        for f in (f"{root}{c}{yy}{sfx} Comdty", f"{root}{c}{y}{sfx} Comdty"):
            rows.append({"root": root, "kind": kind, "period": str(p), "ticker": f})
    return pd.DataFrame(rows)


def pull(refresh: bool = False) -> pd.DataFrame:
    path = RAW / "neighbour_forwards.parquet"
    if path.exists() and not refresh:
        return pd.read_parquet(path)
    res = []
    for z, kinds in ZONES.items():
        for kind, (root, style) in kinds.items():
            r = bb.resolve(_candidates(root, kind, style), f"nb_{z}_{kind}", refresh)
            r["zone"], r["kind"] = z, kind
            res.append(r)
    res = pd.concat(res, ignore_index=True)
    res.to_csv(RAW / "neighbour_contracts.csv", index=False)
    px = bb.bdh_long(res.loc[res.resolved, "ticker"].tolist(), ["PX_SETTLE", "PX_LAST"], "2022-11-01")
    px = px.merge(res[["ticker", "zone", "kind", "period"]], on="ticker", how="left")
    px.to_parquet(path)
    return px


def _table() -> pd.DataFrame:
    """Long settlements for all zones incl. FR: date, zone, kind, period, px."""
    nb = pull()
    # Validity (2026-11-18): the DK1 month root RAR collides with an equity future ('AIR Russell 2k TR')
    # in Mar/Jun/Sep/Dec, and the last-trade-date check alone let it through. Keep only power contracts:
    # contract size >= 600 delivery hours and the dominant name prefix of each zone/kind.
    con = pd.read_csv(RAW / "neighbour_contracts.csv")
    con = con[con.resolved.astype(bool) & (con.fut_cont_size >= 600)].copy()
    con["prefix"] = con.name.astype(str).str.split().str[:2].str.join(" ")
    top = con.groupby(["zone", "kind"]).prefix.agg(lambda s: s.value_counts().index[0])
    con = con[con.apply(lambda r: r.prefix == top[(r.zone, r.kind)], axis=1)]
    nb = nb[nb.ticker.isin(set(con.ticker))]
    nb = nb.assign(px=nb.px_settle).dropna(subset=["px"])[["date", "zone", "kind", "period", "px"]]
    fr = pd.read_parquet(RAW / "futures_settlements.parquet")
    fr = fr[fr.series.isin(FR_SERIES.values())].dropna(subset=["px_settle"])
    inv = {v: k for k, v in FR_SERIES.items()}
    fr = pd.DataFrame({"date": fr.date, "zone": "fr", "kind": fr.series.map(inv), "period": fr.period.astype(str),
                       "px": fr.px_settle})
    return pd.concat([nb, fr], ignore_index=True)


_TAB = None


def zone_prices(asof: pd.Timestamp, months: list[pd.Period]) -> pd.DataFrame:
    """Forward base price per zone and delivery month, from the last settlement on or before asof."""
    global _TAB
    if _TAB is None:
        _TAB = _table()
    t = _TAB[_TAB.date <= asof]
    last = t.sort_values("date").groupby(["zone", "kind", "period"]).px.last()
    out = {}
    for m in months:
        row = {}
        for z in WEIGHTS:
            for kind, per in (("M", str(m)), ("Q", str(m.asfreq("Q"))), ("Y", str(m.year))):
                v = last.get((z, kind, per))
                if v is not None and np.isfinite(v):
                    row[z] = float(v)
                    break
        out[m] = row
    return pd.DataFrame(out).T


def index_price(asof: pd.Timestamp, months: list[pd.Period]) -> pd.Series:
    """Weighted neighbour index per delivery month (weights renormalised over zones with a price)."""
    zp = zone_prices(asof, months)
    w = pd.Series(WEIGHTS)
    vals = {}
    for m, row in zp.iterrows():
        row = row.dropna()
        ww = w[row.index]
        vals[m] = float((row * ww).sum() / ww.sum()) if len(row) else np.nan
    return pd.Series(vals)


def ex_ante_monthly(months: list[pd.Period]) -> pd.Series:
    """For backtests: the index for each delivery month as known at the close before the month starts."""
    out = {}
    for m in months:
        asof = m.start_time - pd.Timedelta(days=1)
        out[m] = index_price(asof, [m]).iloc[0]
    return pd.Series(out)


def hourly_anchor(index: pd.DatetimeIndex, monthly: pd.Series) -> np.ndarray:
    """Constant anchor within each local delivery month (base only)."""
    per = index.tz_convert("Europe/Berlin").tz_localize(None).to_period("M")
    return monthly.reindex(per).to_numpy(dtype=float)
