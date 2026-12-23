"""Broker-reported tanker fixtures (BSRCH TPD:DEX saved search), linked to the fleet.

Bloomberg's Commodities Trade Flows screen lists crude fixtures reported by
Gibson: ship, IMO, fixture date, loading date, load and discharge *region*,
charterer and DWT. No freight rate, no port. A saved search gives the ~1,500
newest (about 11 weeks), so it is pulled daily and accumulated.

What the fleet snapshot adds to each fixture:

* before loading: where the ship is now (freight region of its position),
  ballast or laden, its declared destination and ETA: is it on its way?
* after loading: the voyage the tracker inferred for it (load port, discharge
  port, route) when the load falls near the fixture's loading date;
* for laden crude tankers today: the route their cargo was fixed for, which
  fills in many cargoes whose load port the tracker could not see.

Regions are the feed's freight regions (Arabian Gulf, UKC, USAC...), not
Bloomberg's continental ones; ``freight_region`` places a lat/lon in them
(config.FREIGHT_BOXES) and ``dest_freight_region`` a declared destination.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from OilTankerTracker import bbg
from OilTankerTracker import config as C

log = logging.getLogger(__name__)

RENAME = {
    "Ship_Name": "ship_name", "Imo_Number": "imo", "Fixture_Date": "fixture_date",
    "Loading_Date": "loading_date", "Normalized_Origin_Region": "origin",
    "Normalized_Destination_Region_1": "destination", "Cargo_Product": "cargo",
    "Charterer": "charterer", "Dwt": "dwt", "Source": "source",
}
# One fixture. The same ship, day and route reported twice with a loading date
# a day apart is kept twice but flagged (``dup_suspect``).
KEY = ["search", "imo", "fixture_date", "loading_date", "origin", "destination", "charterer"]
COLS = ["search", *[c for c in RENAME.values()], "size_class", "first_pulled", "last_pulled"]

# Fixture destination regions that stand for several freight regions.
DEST_GROUPS = {
    "East": {"China", "Japan", "Korea", "South East Asia", "India", "Russia Far East"},
    "West": {"UKC", "West Mediterranean", "Baltic Sea", "USAC", "Caribbean"},
    "Africa": {"West Africa", "South Africa", "Red Sea"},
}


# --- Regions ------------------------------------------------------------------------

def freight_region(lat, lon) -> np.ndarray:
    """Freight region of each position (config.FREIGHT_BOXES, first match), else "Other"."""
    lat = np.asarray(lat, dtype=float)
    lon = np.asarray(lon, dtype=float)
    out = np.full(lat.shape, "Other", dtype=object)
    free = np.ones(lat.shape, dtype=bool)
    for name, la0, la1, lo0, lo1 in C.FREIGHT_BOXES:
        hit = free & (lat >= la0) & (lat <= la1) & (lon >= lo0) & (lon <= lo1)
        out[hit] = name
        free &= ~hit
    out[np.isnan(lat) | np.isnan(lon)] = None
    return out


def dest_freight_region(port_name: pd.Series, country: pd.Series) -> pd.Series:
    """Freight region of a declared destination: the port if listed, else its country."""
    by_port = port_name.astype(object).map(C.FREIGHT_PORTS)
    by_country = country.astype(object).map(C.FREIGHT_COUNTRY)
    return by_port.where(by_port.notna(), by_country).astype(object)


def region_matches(fixture_region: pd.Series, region: pd.Series) -> pd.Series:
    """Does a freight region fall in a fixture's region (handles "East", "West", "Africa")."""
    out = fixture_region.astype(object) == region.astype(object)
    for group, members in DEST_GROUPS.items():
        out |= (fixture_region.astype(object) == group) & region.astype(object).isin(members)
    return out.fillna(False).astype(bool)


def size_class(dwt: pd.Series) -> pd.Series:
    out = pd.Series(pd.NA, index=dwt.index, dtype="string")
    for lo, name in sorted(C.SIZE_CLASSES):
        out[dwt >= lo] = name
    return out


# --- Pull and store -----------------------------------------------------------------

def normalise(raw: pd.DataFrame, search: str, pulled_at: pd.Timestamp) -> pd.DataFrame:
    missing = set(RENAME) - set(raw.columns)
    if missing:
        raise ValueError(f"fixture search {search}: columns missing {sorted(missing)}; "
                         f"got {list(raw.columns)}")
    df = raw[list(RENAME)].rename(columns=RENAME)
    df["imo"] = pd.to_numeric(df["imo"], errors="coerce").astype("Int64")
    df["dwt"] = pd.to_numeric(df["dwt"], errors="coerce")
    for c in ("fixture_date", "loading_date"):
        df[c] = pd.to_datetime(df[c].replace("", None), errors="coerce")
    for c in ("ship_name", "origin", "destination", "cargo", "charterer", "source"):
        df[c] = df[c].astype("string").str.strip().replace("", pd.NA)
    df.insert(0, "search", search)
    df["size_class"] = size_class(df["dwt"])
    df["first_pulled"] = pulled_at
    df["last_pulled"] = pulled_at
    return df[COLS]


def merge(stored: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    """Append a pull: rows already stored keep their first_pulled, get the new last_pulled."""
    if stored is None or stored.empty:
        out = new.drop_duplicates(KEY)
    else:
        allf = pd.concat([stored, new], ignore_index=True)
        first = allf.groupby(KEY, dropna=False)["first_pulled"].transform("min")
        allf["first_pulled"] = first
        out = allf.sort_values("last_pulled").drop_duplicates(KEY, keep="last")
    out = out.sort_values(["fixture_date", "loading_date", "imo"], ascending=[False, False, True])
    out["dup_suspect"] = out.duplicated(["search", "imo", "fixture_date"], keep=False)
    return out.reset_index(drop=True)


def pull_all(bikeys: dict[str, str] | None = None) -> dict:
    """Pull every configured fixture search and merge into FIXTURES_FILE."""
    bikeys = {k: v for k, v in (bikeys or C.FIXTURE_BIKEYS).items() if v}
    if not bikeys:
        return {"skipped": "no fixture BIKEYs configured"}
    now = pd.Timestamp.now(tz="UTC")
    stored = load()
    summary, frames = {}, []
    for name, key in bikeys.items():
        raw = bbg.pull_tpd(key)
        if raw.empty:
            log.warning("fixture search %s (%s) came back empty", name, key)
            summary[name] = 0
            continue
        df = normalise(raw, name, now)
        prev = stored[stored["search"] == name] if len(stored) else stored
        if len(prev) and df["fixture_date"].min() > prev["fixture_date"].max():
            log.warning("fixtures %s: gap between stored (to %s) and this pull (from %s)",
                        name, prev["fixture_date"].max().date(), df["fixture_date"].min().date())
        n_new = len(df) - (len(df.merge(prev[KEY], on=KEY)) if len(prev) else 0)
        log.info("fixtures %s: %d rows, fixed %s to %s, %d new", name, len(df),
                 df["fixture_date"].min().date(), df["fixture_date"].max().date(), n_new)
        frames.append(df)
        summary[name] = {"rows": len(df), "new": int(n_new)}
    if frames:
        out = merge(stored, pd.concat(frames, ignore_index=True))
        C.OUT_DIR.mkdir(parents=True, exist_ok=True)
        out.to_parquet(C.FIXTURES_FILE, index=False)
        summary["stored_total"] = len(out)
    return summary


def load() -> pd.DataFrame:
    return pd.read_parquet(C.FIXTURES_FILE) if C.FIXTURES_FILE.exists() else pd.DataFrame(columns=COLS)


# --- Link to the fleet ---------------------------------------------------------------

SHIP_COLS = ["imo", "name", "vessel_type_4", "vessel_class", "lat", "lon", "laden", "in_port",
             "stale", "nav_status", "dest", "dest_country", "eta", "cargo_t", "cargo_product",
             "depart_port_name", "arrival_port_name", "last_seen"]


def ship_state(snap: pd.DataFrame) -> pd.DataFrame:
    """Snapshot columns used here plus position and destination freight regions."""
    s = snap[SHIP_COLS].copy()
    s["pos_region"] = freight_region(s["lat"], s["lon"])
    s["dest_fr"] = dest_freight_region(s["dest"], s["dest_country"])
    s["region_ahead"] = s["dest_fr"].where(~s["laden"].fillna(False).astype(bool) & s["dest_fr"].notna(),
                                           s["pos_region"])
    return s


def link_upcoming(fix: pd.DataFrame, snap: pd.DataFrame, today: pd.Timestamp,
                  days: int = C.FIXTURE_LOOKAHEAD_DAYS) -> pd.DataFrame:
    """Fixtures loading from 3 days ago to ``days`` ahead, with where the ship is now."""
    today = pd.Timestamp(today).tz_localize(None).normalize()
    f = fix[(fix["loading_date"] >= today - pd.Timedelta(days=3))
            & (fix["loading_date"] <= today + pd.Timedelta(days=days))].copy()
    f = f.merge(ship_state(snap), on="imo", how="left", indicator="_m")
    laden = f["laden"].fillna(False).astype(bool)
    at_origin = region_matches(f["origin"], f["pos_region"])
    to_origin = region_matches(f["origin"], f["dest_fr"])
    status = pd.Series("ballast, elsewhere", index=f.index, dtype=object)
    status[~laden & to_origin] = "ballast, heading to load region"
    status[laden] = "laden (previous cargo or already loaded)"
    status[laden & at_origin] = "laden in load region (loaded?)"
    status[~laden & at_origin] = "ballast, in load region"
    status[f["stale"].fillna(False).astype(bool)] = "no AIS > 3 d"
    status[f["_m"] == "left_only"] = "not in fleet pull"
    f["now"] = status
    return f.drop(columns="_m").sort_values(["loading_date", "origin", "dwt"],
                                             ascending=[True, True, False])


def match_voyages(fix: pd.DataFrame, voy: pd.DataFrame, before_days: int = 5,
                  after_days: int = 15) -> pd.DataFrame:
    """Past fixtures matched to the inferred voyage whose load fell near the loading
    date (load departure, else load arrival, within [-before, +after] days)."""
    if voy.empty:
        return pd.DataFrame()
    v = voy[voy["load_port"].notna()].copy()
    v["load_t"] = v["load_departure"].fillna(v["load_arrival"]).dt.tz_convert(None)
    m = fix.merge(v[["imo", "voyage_no", "status", "load_t", "load_port", "load_country",
                     "discharge_port", "discharge_country", "discharge_arrival", "via",
                     "chokepoints", "distance_nm", "cargo_t", "declared_dest"]],
                  on="imo", how="inner")
    lag = (m["load_t"] - m["loading_date"]).dt.total_seconds() / 86400
    m["load_region_fr"] = dest_freight_region(m["load_port"], m["load_country"])
    # A load in another region is a different cargo (previous voyage, failed fixture).
    same = region_matches(m["origin"], m["load_region_fr"]) | m["load_region_fr"].isna()
    m = m[(lag >= -before_days) & (lag <= after_days) & same].assign(lag_days=lag)
    return m.sort_values("lag_days", key=abs).drop_duplicates(KEY).reset_index(drop=True)


def laden_by_fixture(fix: pd.DataFrame, snap: pd.DataFrame, voy: pd.DataFrame,
                     lookback_days: int = 70) -> pd.DataFrame:
    """Each laden, fresh crude tanker today with the latest fixture it could be
    carrying: loading date in the last ``lookback_days`` (and at most 3 days ahead),
    and, when the tracker knows the load, within 10 days of it and in the fixture's region."""
    today = snap["snapshot_time"].iloc[0].tz_convert(None)
    s = snap[snap["laden"].fillna(False).astype(bool) & ~snap["stale"].fillna(False).astype(bool)
             & (snap["vessel_type_4"] == "Crude Oil Tanker")][["imo", "name", "cargo_t", "vessel_class"]]
    f = fix[(fix["loading_date"] >= today - pd.Timedelta(days=lookback_days))
            & (fix["loading_date"] <= today + pd.Timedelta(days=3))]
    m = s.merge(f[["imo", "loading_date", "origin", "destination", "charterer", "size_class"]],
                on="imo", how="inner")
    open_v = voy[~voy["status"].str.startswith("completed")].drop_duplicates("imo", keep="last")
    m = m.merge(open_v[["imo", "load_departure", "load_arrival", "load_port", "load_country"]],
                on="imo", how="left")
    load_t = m["load_departure"].fillna(m["load_arrival"]).dt.tz_convert(None)
    load_fr = dest_freight_region(m["load_port"], m["load_country"])
    ok = load_t.isna() | (((load_t - m["loading_date"]).abs() <= pd.Timedelta(days=10))
                          & (load_fr.isna() | region_matches(m["origin"], load_fr)))
    m = m[ok].sort_values("loading_date").drop_duplicates("imo", keep="last")
    return m.drop(columns=["load_departure", "load_arrival", "load_country"]).reset_index(drop=True)


def tonnage_balance(fix: pd.DataFrame, snap: pd.DataFrame,
                    days: int = C.TONNAGE_WINDOW_DAYS) -> pd.DataFrame:
    """Per load region and class: fixtures loading in the next ``days`` vs crude
    tankers in ballast, heading to (or, no destination, sitting in) that region and
    not on any fixture still to load. "Unfixed" means not in this feed: COA, own
    tonnage and private fixtures are not reported, so it is an upper bound."""
    today = snap["snapshot_time"].iloc[0].tz_convert(None).normalize()
    f = fix[(fix["loading_date"] >= today) & (fix["loading_date"] <= today + pd.Timedelta(days=days))]
    fixed_ahead = set(fix.loc[fix["loading_date"] >= today - pd.Timedelta(days=2), "imo"].dropna())
    s = ship_state(snap)
    s["dwt"] = snap["dwt"].to_numpy()
    s["size_class"] = size_class(s["dwt"])
    open_ = s[(s["vessel_type_4"] == "Crude Oil Tanker") & ~s["laden"].fillna(False).astype(bool)
              & ~s["stale"].fillna(False).astype(bool) & ~s["imo"].isin(fixed_ahead)
              & (s["dwt"] >= 55_000)]
    demand = f.groupby(["origin", "size_class"]).size().rename("fixtures_next")
    supply = open_.groupby(["region_ahead", "size_class"]).size().rename("unfixed_ballasters")
    supply.index.names = ["origin", "size_class"]
    t = pd.concat([demand, supply], axis=1).fillna(0).astype(int)
    t = t[t["fixtures_next"] > 0]
    t["ballasters_per_fixture"] = (t["unfixed_ballasters"] / t["fixtures_next"]).round(1)
    return t.reset_index().sort_values(["origin", "size_class"])
