"""Monthly installed wind and solar capacity (MW), 2015-01 .. 2028-12.

Method (approved by the user 2026-11-18: "extrapolate ... at the right pace"):
1. Anchor points: SMARD annual installed capacity, which is the value on 1 January of each year
   (nuclear shows 4,056 MW for 2023, the three units that ran until April 2023). Years 2015-2026.
2. Between two 1-January points: linear in months. This is interpolation, an estimate, not a data point.
3. After 1 Jan 2026: add the Bundesnetzagentur monthly net additions (MaStR, Tab. 1 of
   EEStatistikMaStR_XLS.xlsx), which cover Oct 2025 - Oct 2026. An addition in month m counts from
   month m+1.
4. After the last month with data: continue at the trailing-12-month average pace. This is extrapolation.
SMARD (ENTSO-E based) and MaStR measure capacity differently, so the level is SMARD's and only the
increments come from MaStR. Load factors use the same series, so generation volumes stay consistent.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SMARD_CAP = ROOT / "data" / "raw" / "smard" / "smard_installed_capacity_year.csv"
BNETZA_EE = ROOT / "data" / "raw" / "plants" / "bnetza_ee_statistik_mastr_20261117.xlsx"

TECH = {"solar": ("Photovoltaics", "Solare Strahlungsenergie"),
        "wind_on": ("Wind onshore", "Windenergie an Land"),
        "wind_off": ("Wind offshore", "Windenergie auf See")}


def _num(x) -> float:
    if isinstance(x, str):                       # '1.805,0*' (preliminary, German format)
        return float(x.replace("*", "").replace(".", "").replace(",", "."))
    return float(x)


def monthly_additions() -> pd.DataFrame:
    d = pd.read_excel(BNETZA_EE, header=None)
    start = d.index[d.iloc[:, 0].astype(str).str.contains("Nettozubau der Bruttoleistung", na=False)][0]
    hdr = d.iloc[start + 1].tolist()
    rows = d.iloc[start + 3:start + 3 + 13]
    out = pd.DataFrame(index=pd.PeriodIndex(pd.to_datetime(rows.iloc[:, 0]), freq="M"))
    for k, (_, de) in TECH.items():
        j = hdr.index(de)
        out[k] = [_num(v) for v in rows.iloc[:, j]]
    return out


def monthly_capacity(end: str = "2028-12") -> pd.DataFrame:
    cap = pd.read_csv(SMARD_CAP, index_col=0)
    adds = monthly_additions()
    months = pd.period_range("2015-01", end, freq="M")
    out = pd.DataFrame(index=months, columns=list(TECH), dtype=float)
    for k, (smard_name, _) in TECH.items():
        pts = pd.Series({pd.Period(f"{y}-01", "M"): cap.loc[y, smard_name] for y in cap.index})
        s = pd.Series(index=months, dtype=float)
        s[pts.index] = pts.values
        last = pts.index.max()
        s[:last] = s[:last].interpolate()                         # step 2
        pace = adds[k].iloc[-12:].mean()                          # step 4 pace, MW per month
        level = s[last]
        for m in months[months > last]:
            prev = m - 1
            add = adds[k].get(prev, None) if prev in adds.index else None
            level += add if add is not None and prev >= last else pace
            s[m] = level
        out[k] = s
    out.attrs["method"] = __doc__
    return out


def hourly_capacity(index: pd.DatetimeIndex) -> pd.DataFrame:
    """Capacity (MW) for each UTC hour, using the Europe/Berlin calendar month."""
    m = monthly_capacity()
    per = index.tz_convert("Europe/Berlin").tz_localize(None).to_period("M")
    return m.reindex(per).set_axis(index)
