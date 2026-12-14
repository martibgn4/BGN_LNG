"""Crude grades on the water and where they are going.

A cargo's grade is read from its load terminal (config.GRADE_PORTS). The load
terminal is the voyage's load port when the tracker saw the load, else the
ship's last departure when that is not a bunker hub or waypoint. Where neither
names a grade, the crude fixture (if any) still gives the load region:
"Unknown grade (Arabian Gulf)". Destinations are freight regions of the
declared destination (fixtures.dest_freight_region), else the fixture's.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from OilTankerTracker import config as C
from OilTankerTracker import fixtures as F
from OilTankerTracker import voyages as V

CRUDE_BBL_PER_T = C.BBL_PER_T["Crude/Condensates"]


def grade_of(port: pd.Series) -> pd.Series:
    return port.astype(object).map(C.GRADE_PORTS)


def laden_crude(snap: pd.DataFrame, voy: pd.DataFrame, fix: pd.DataFrame | None) -> pd.DataFrame:
    """Laden crude cargoes seen in the last STALE_DAYS, >= REPORT_MIN_DWT, with grade,
    load terminal and destination region."""
    s = snap[(snap["cargo_product"] == "Crude/Condensates") & snap["laden"].fillna(False).astype(bool)
             & ~snap["stale"].fillna(False).astype(bool) & (snap["dwt"] >= C.REPORT_MIN_DWT)].copy()
    open_v = voy[~voy["status"].str.startswith("completed")].drop_duplicates("imo", keep="last")
    s = s.merge(open_v[["imo", "load_port", "load_country"]], on="imo", how="left")
    skip = set(C.WAYPOINT_PORTS) | set(V.BUNKER_HUBS)
    last_ok = s["depart_port_name"].where(~s["depart_port_name"].isin(skip))
    s["terminal"] = s["load_port"].fillna(last_ok)
    s["grade"] = grade_of(s["terminal"])
    s["dest_fr"] = F.dest_freight_region(s["dest"], s["dest_country"])
    if fix is not None and len(fix):
        lb = F.laden_by_fixture(fix, snap, voy)[["imo", "origin", "destination", "charterer"]]
        s = s.merge(lb, on="imo", how="left")
    else:
        s[["origin", "destination", "charterer"]] = pd.NA
    unknown = s["grade"].isna()
    s.loc[unknown & s["origin"].notna(), "grade"] = "Unknown grade (" + s["origin"].astype(str) + ")"
    s["grade"] = s["grade"].fillna("Unknown grade, unknown origin")
    s["dest_region"] = s["dest_fr"].fillna(s["destination"]).fillna("For orders / unknown")
    s["mb"] = s["cargo_t"] * CRUDE_BBL_PER_T / 1e6
    return s


def on_water_by_grade(lc: pd.DataFrame, px: pd.DataFrame | None = None, top_dest: int = 8) -> pd.DataFrame:
    """Million barrels on the water by grade x destination region (biggest regions as
    columns), with the grade's price differential where Bloomberg has one."""
    if lc.empty:
        return pd.DataFrame()
    dests = lc.groupby("dest_region")["mb"].sum().sort_values(ascending=False)
    keep = [d for d in dests.index[:top_dest] if d != "For orders / unknown"]
    col = lc["dest_region"].where(lc["dest_region"].isin(keep), "Other / unknown")
    t = lc.assign(col=col).pivot_table(index="grade", columns="col", values="mb", aggfunc="sum", fill_value=0)
    t = t[[c for c in keep if c in t.columns] + (["Other / unknown"] if "Other / unknown" in t.columns else [])]
    t["Total mb"] = t.sum(axis=1)
    t["Ships"] = lc.groupby("grade").size()
    known = ~t.index.str.startswith("Unknown")
    t = pd.concat([t[known].sort_values("Total mb", ascending=False),
                   t[~known].sort_values("Total mb", ascending=False)])
    if px is not None and len(px):
        from OilTankerTracker import prices as P
        diffs = {}
        for g in t.index:
            key, bench = C.GRADE_PRICE.get(g, (None, None))
            if key and key in px and px[key].notna().any():
                kind = C.PRICE_TICKERS[key][2]
                if kind == "osp":
                    diffs[g] = f"OSP {px[key].dropna().iloc[-1]:+.2f}"
                else:
                    b, basis = P.price_basis(px, key)
                    v = (px[key] - px[b]).dropna()
                    if len(v):
                        diffs[g] = f"{v.iloc[-1]:+.2f} vs {P.BENCH_LABEL[b]}" + (" (OSP)" if basis == "formula" else "")
        t["Price diff ($/bbl)"] = pd.Series(diffs)
    total = t.drop(columns=[c for c in ("Price diff ($/bbl)",) if c in t]).sum()
    t.loc["Total"] = total
    t["Ships"] = t["Ships"].astype(int)
    return t.rename_axis("Grade (mb on water)").reset_index()


def exports_by_grade(voy: pd.DataFrame, asof: pd.Timestamp, days: int = 30) -> pd.DataFrame:
    """Crude loads the tracker dated in the last ``days`` (voyage load departure), by
    grade: cargoes, mb and kb/d. Counts only loads the snapshots saw, so it grows as
    history builds; day-one loads are 'assumed' from the last departure."""
    v = voy[voy["cargo_product"].eq("Crude/Condensates") & voy["load_departure"].notna()].copy()
    v = v[v["load_departure"] > asof - pd.Timedelta(days=days)]
    if v.empty:
        return pd.DataFrame()
    v["grade"] = grade_of(v["load_port"]).fillna("Other: " + v["load_country"].fillna("?"))
    v["mb"] = v["cargo_t"] * CRUDE_BBL_PER_T / 1e6
    g = v.groupby("grade").agg(Cargoes=("imo", "size"), mb=("mb", "sum"),
                               Observed=("load_confidence", lambda c: int((c == "observed").sum())))
    g["kb/d"] = g["mb"] * 1e3 / days
    dest = v["declared_dest_country"].replace({"Status": "For orders", "Unknown": "?"}).fillna("?")
    top_dest = v.assign(d=dest).groupby("grade")["d"].agg(
        lambda d: ", ".join(d.value_counts().index[:3]))
    g["Main declared destinations"] = top_dest
    g = g.sort_values("mb", ascending=False)
    return g.rename_axis(f"Grade (loads, last {days} d)").reset_index()
