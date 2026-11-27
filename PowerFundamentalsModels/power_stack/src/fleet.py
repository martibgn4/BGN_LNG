"""German thermal fleet from the Bundesnetzagentur Kraftwerksliste (MaStR, as of 2026-11-05).

In the market in year Y, a unit must satisfy:
- status 'InBetrieb' (operating), or closed/mothballed with Jahr_Stilllegung > Y (it ran during Y);
- commissioned <= Y.
Units in Netzreserve, Kapazitaetsreserve, 'besonderes netztechnisches Betriebsmittel' or the KVBG
lignite stand-by are OUT of the market. They are dispatched by TSOs, not by price.
Exception (stated assumption): the Ersatzkraftwerkebereithaltungsgesetz let reserve coal, lignite and
oil units return to the market until 31 March 2024. Units now in grid reserve are therefore counted in
the market up to that date.

Every number below is an ASSUMPTION unless it comes from the plant list. Each one is documented in
REPORT.md (Task A).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data_plants import load as load_plants

RESERVE_STATUSES = ("Netzreserve", "Kapazit", "besonderes netztechnisches", "zeitl. gestreckte")
EKBG_RETURN_END = pd.Timestamp("2024-03-31")

# technology -> (efficiency LHV = a + b*(year-y0), clipped to [lo, hi]), fuel, VOM EUR/MWh_el
# Efficiency ranges follow typical German fleet values by vintage (DIW Data Documentation 68, 2013,
# Table 4; OPSD conventional plant list efficiency estimates). Values are assumptions, not plant data.
TECH = {
    "Lignite":            dict(a=0.31, b=0.0025, y0=1960, lo=0.31, hi=0.43, fuel="lignite", vom=3.5),
    "Hard coal":          dict(a=0.33, b=0.0028, y0=1960, lo=0.33, hi=0.46, fuel="coal", vom=3.5),
    "CCGT":               dict(a=0.40, b=0.0060, y0=1980, lo=0.42, hi=0.60, fuel="gas", vom=2.5),
    "Gas CHP turbine":    dict(a=0.30, b=0.0020, y0=1980, lo=0.30, hi=0.40, fuel="gas", vom=3.5),
    "Gas steam":          dict(a=0.32, b=0.0020, y0=1960, lo=0.32, hi=0.40, fuel="gas", vom=3.0),
    "OCGT":               dict(a=0.28, b=0.0030, y0=1980, lo=0.28, hi=0.40, fuel="gas", vom=4.0),
    "Gas engine":         dict(a=0.38, b=0.0020, y0=2000, lo=0.38, hi=0.46, fuel="gas", vom=6.0),
    "Oil":                dict(a=0.28, b=0.0020, y0=1970, lo=0.28, hi=0.38, fuel="oil", vom=5.0),
}
# tCO2 per MWh of fuel, LHV basis. UBA, CO2-Emissionsfaktoren fuer fossile Brennstoffe (Climate Change 29/2022):
# natural gas ~56 t/TJ -> 0.202; hard coal ~94 t/TJ -> 0.338; raw lignite ~111 t/TJ -> 0.400;
# light heating oil ~74 t/TJ -> 0.267.
EMISSION = {"gas": 0.202, "coal": 0.338, "lignite": 0.400, "oil": 0.267}


def classify(row) -> str | None:
    f, t = row.fuel_de, row.technology_de or ""
    if f == "Braunkohle":
        return "Lignite"
    if f == "Steinkohle":
        return "Hard coal"
    if f == "Mineraloelprodukte":
        return "Oil"
    if f == "Erdgas":
        if t == "GasturbinenmitnachgeschalteterDampfturbine":
            return "CCGT"
        if t == "GasturbinenmitAbhitzekessel":
            return "Gas CHP turbine"
        if t == "GasturbinenohneAbhitzekessel":
            return "OCGT"
        if t == "Verbrennungsmotor":
            return "Gas engine"
        return "Gas steam"
    return None   # biomass, waste, hydro, storage, other: handled as must-run / storage from actual data


def plants() -> pd.DataFrame:
    d = load_plants().copy()
    d["tech"] = d.apply(classify, axis=1)
    d["reserve_now"] = d.status.str.contains("|".join(RESERVE_STATUSES), na=False)
    d["closed"] = d.status.str.contains("stillgelegt", na=False)
    return d


def fleet_on(date: pd.Timestamp) -> pd.DataFrame:
    """Dispatchable thermal units in the market on `date`, with efficiency, emission factor and VOM."""
    d = plants()
    d = d[d.tech.notna() & d.net_mw.gt(0)]
    y = date.year
    comm = d.year_commissioned.fillna(1900) <= y
    op = d.status.eq("InBetrieb")
    ran = d.closed & d.year_closed.gt(y)
    ekbg = d.reserve_now & d.tech.isin(["Hard coal", "Lignite", "Oil"]) & (date <= EKBG_RETURN_END)
    f = d[comm & (op | ran | ekbg)].copy()
    yr = f.year_commissioned.fillna(f.year_commissioned.median())
    eff = np.empty(len(f))
    for i, (t, yy) in enumerate(zip(f.tech, yr)):
        p = TECH[t]
        eff[i] = np.clip(p["a"] + p["b"] * (yy - p["y0"]), p["lo"], p["hi"])
    f["eff"] = eff
    f["fuel"] = f.tech.map(lambda t: TECH[t]["fuel"])
    f["ef"] = f.fuel.map(EMISSION)
    f["vom"] = f.tech.map(lambda t: TECH[t]["vom"])
    return f[["mastr_id", "name", "tech", "fuel", "net_mw", "year_commissioned", "chp", "eff", "ef", "vom", "status"]]


def storage_on(date: pd.Timestamp) -> dict:
    """Pumped hydro and large batteries in operation (MW) from the plant list, units >= 10 MW."""
    d = load_plants()
    y = date.year
    ok = (d.year_commissioned.fillna(1900) <= y) & (d.status.eq("InBetrieb") | d.year_closed.gt(y))
    return {"phs_mw": d[ok & d.fuel_de.eq("Pumpspeicher")].net_mw.sum(),
            "battery_mw": d[ok & d.fuel_de.eq("Batteriespeicher")].net_mw.sum()}


def summary(date: pd.Timestamp) -> pd.DataFrame:
    f = fleet_on(date)
    g = f.groupby("tech").agg(units=("net_mw", "size"), gw=("net_mw", lambda s: s.sum() / 1000),
                              eff_min=("eff", "min"), eff_mean=("eff", "mean"), eff_max=("eff", "max"))
    return g.round(3)
