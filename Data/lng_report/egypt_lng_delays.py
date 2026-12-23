"""Egypt LNG discharge-delay monitor.

Answers one question for the desk: *is a queue building at Egypt's import
terminals, and how long will the next cargoes wait to discharge?*

Four Bloomberg pulls, all via ``blp.bsrch`` (no Excel needed):

1. **Area vessels** -- the desk's BSRCH on "BigEgyptPolygon" (``33047260:2``:
   Egypt, the Med approaches off Port Said, Suez, Gulf of Suez, Gulf of Aqaba):
   every in-service LNG tanker seen inside it in the last ``AOI_DAYS`` days.
   "Seen in the last N days" means it also returns ships that have already
   *left* -- those are recent discharges, not queue. The same search asked
   about past single-day windows gives how long each laden ship has been in
   the area, which is how a cargo held off Port Said is told from one arriving.
2. **FSRUs** -- Bloomberg files the regas units as ``FPSO (...)``, not as
   ``LNG Tanker``, so the polygon query never returns them. Pulled separately
   and kept if they have a gas capacity and sit in the region.
3. **LNG fleet** -- every in-service LNG tanker worldwide, for cargoes that have
   *declared* an Egyptian destination (the inbound queue).
4. **Discharge history** -- the imports saved search (``TPD:DEX``) logs every
   completed berth visit per FSRU. It gives the realised cadence of each berth,
   which is what calibrates the queue forecast.

5. **Agents' FSRU line-up** -- not Bloomberg: the daily Excel the desk saves to
   ``egypt_lineup.LINEUP_DIR``. The newest file gives the official picture:
   who is alongside which FSRU (ATB / ETD), who is allocated to which FSRU
   and in what order, and FSRUs out of service. It overrides the AIS guess
   where they disagree (a ship the line-up has alongside is "Discharging"),
   fixes FSRU allocations and official ETBs in the queue model, and is
   cross-checked against AIS in its own report section.

Each vessel in the area is put in one state:

    Discharging          laden, alongside an FSRU (or moored in an import zone)
    Waiting to discharge laden, in an import zone, not alongside; or laden for
                         Ain Sokhna and held short of it (off Port Said, in the
                         canal) for 2+ days inside the polygon
    Discharged/leaving   ballast in an import zone, or a recent visitor now gone
    Inbound              laden, declared Egyptian destination, not yet arrived
    Export terminal      at Damietta / Idku (load side, or Damietta FSRU)
    Suez transit         in a canal anchorage, not bound for Egypt
    Other                anything else in the polygon

The queue forecast is a first-come-first-served simulation: each active FSRU
takes a new cargo every ``cycle`` days, where ``cycle`` is that berth's median
gap between cargoes over the last 60 days (send-out bound, not berth bound --
the ship itself is alongside for under two days). Queue = ships already waiting
plus declared inbound cargoes. It is a **lower bound** on waiting: cargoes still
"FOR ORDERS" are not in it.

Bloomberg only holds the *current* state, so every run records the day in a
local history (``egypt_lng_history``: summary, vessel, inbound and FSRU logs,
plus an ever-growing discharge archive). The report's "What changed", trend
charts and realised-wait table are built from it.

Scheduled: Windows task "Egypt LNG delays", daily 10:00, via
``run_egypt_lng_delays.cmd`` (log in ``output/egypt_lng/logs``). Bookmark
``output/egypt_lng/egypt_lng_delays_latest.html``.

Run (from the repo root, with the desk's env_local):
    python -m Data.lng_report.egypt_lng_delays
    python -m Data.lng_report.egypt_lng_delays --out C:\\somewhere\\egypt.html --no-snapshot
"""

from __future__ import annotations

import argparse
import os
import warnings
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from Data.lng_report import egypt_lineup as el
from Data.lng_report.config import REPO_ROOT
from Data.lng_report.styling import dark_layout

# --- Bloomberg query parameters ----------------------------------------------

# "BigEgyptPolygon": the desk's polygon 33047260, version 2, widened on
# 2026-11-12 to take in the Med approaches north of Port Said, where Ain Sokhna
# cargoes wait for Suez clearance. Version 1 was the original, tighter area.
AOI_ID = "POLYGON:33047260:2"
AOI_NAME = "BigEgyptPolygon"
AOI_DAYS = 3

# A laden Ain Sokhna cargo that has been inside the polygon this long without
# berthing is waiting (for Suez clearance and/or a berth slot), not "inbound".
# Steaming from the polygon edge to Ain Sokhna, canal included, takes ~1-1.5 d.
WAIT_MIN_DAYS_DECLARED = 2.0
# Same, for a laden ship north of the canal that only declares "Port Said" (or
# a bare "Egypt"): usually an Ain Sokhna cargo not yet cleared. A higher bar,
# as Asia-bound ships also sit at Port Said for a day or so.
WAIT_MIN_DAYS_UNDECLARED = 3.0
# How far back to look, one daily polygon window at a time, for when a ship
# entered the area. Stops early once no candidate is still found.
PRESENCE_MAX_DAYS = 30
# Port Said to Ain Sokhna: canal convoy plus the run down the Gulf of Suez.
SUEZ_TRANSIT_DAYS = 1.0
SHORT_OF_TERMINAL = ("North of Suez (Med)", "Suez Canal", "Gulf of Suez / Red Sea")

# The desk's original OUTPUT list plus DESTINATION (raw AIS text), ETA,
# HEADING and GAS_CAPACITY, all verified on 2026-11-11. NB: a single unknown
# field makes BSRCH return an *empty* frame with no error, so add fields one at
# a time and check.
AREA_FIELDS = [
    "IMO", "VESSEL_NAME", "LAST_SEEN", "NAVIGATION_STATUS", "DWT", "DRAFT_PCT",
    "CARGO_STATUS", "CARGO_PRODUCT", "CARGO_QUANTITY", "CURRENT_DRAFT",
    "MAX_DRAFT", "NORMALIZED_DESTINATION", "NORMALIZED_COUNTRY_REGION",
    "ARRIVAL_PORT", "ARRIVAL_TIME", "VESSEL_TYPE_4", "VESSEL_CLASS",
    "BENEFICIAL_OWNER", "SERVICE_SPEED", "LONGITUDE", "LATITUDE",
    "DESTINATION", "ETA", "HEADING", "GAS_CAPACITY",
]
FSRU_FIELDS = [
    "IMO", "VESSEL_NAME", "LAST_SEEN", "NAVIGATION_STATUS", "DRAFT_PCT",
    "CURRENT_DRAFT", "DESTINATION", "GAS_CAPACITY", "LONGITUDE", "LATITUDE",
]
FPSO_TYPE = "FPSO (Floating, Production, Storage, Offloading)"

# Saved search behind Data.bloomberg_bsrch's import panel: completed discharges,
# all countries, roughly the last four months (capped at 2,000 rows).
IMPORTS_BIKEY = "CDFFYQDO5ZXIZLGLIE4UGUQOY"

# Bloomberg column label -> our name. Covers both xbbg 0.10 (env_local) and
# 0.12, which label identically but type differently (0.10 returns objects).
COLUMN_MAP = {
    "IMO": "imo", "Vessel Name": "name", "Last Seen": "last_seen",
    "Navigation Status": "nav_status", "DWT": "dwt", "Draft %": "draft_pct",
    "Cargo status": "cargo_status", "Cargo product": "cargo_product",
    "Cargo quantity": "cargo_t", "Current Draft (meters)": "draft_m",
    "Max Draft (meters)": "max_draft_m", "Destination (normalized)": "dest",
    "Destination Country/Region (normalized)": "dest_country",
    "Arrival port": "arrival_port", "Arrival time": "arrival_time",
    "Vessel Type 4": "vessel_type", "Vessel Class": "vessel_class",
    "Beneficial Owner": "owner", "Service Speed (knots)": "service_speed",
    "Longitude": "lon", "Latitude": "lat", "Destination": "dest_raw",
    "ETA": "eta", "Heading": "heading",
    "Gas Capacity (cubic meters)": "capacity_m3",
    "Operational Status": "op_status",
}
NUMERIC = ["imo", "dwt", "draft_pct", "cargo_t", "draft_m", "max_draft_m",
           "service_speed", "lon", "lat", "heading", "capacity_m3"]
DATETIMES = ["last_seen", "arrival_time", "eta"]

# --- Geography ----------------------------------------------------------------


@dataclass(frozen=True)
class Zone:
    name: str
    lat: float
    lon: float
    radius_km: float
    role: str          # "import" | "export" | "canal"
    country: str = "Egypt"


# Centres and radii set from the 2026-11-11 positions: each import zone covers
# its FSRUs and the anchorage where carriers wait; the Suez-south anchorage sits
# ~20 km from Ain Sokhna and must not overlap it.
ZONES = [
    Zone("Ain Sokhna", 29.58, 32.40, 12, "import"),
    Zone("Aqaba (Jordan)", 29.37, 34.96, 15, "import", "Jordan"),
    Zone("Damietta", 31.55, 31.70, 30, "export"),
    Zone("Idku", 31.33, 30.19, 20, "export"),
    Zone("Suez South anchorage", 29.85, 32.56, 18, "canal"),
    Zone("Port Said anchorage", 31.45, 32.30, 25, "canal"),
]
ZONE_BY_NAME = {z.name: z for z in ZONES}

# A carrier discharging ship-to-ship lies alongside the FSRU: AIS antennae are
# then a few hundred metres apart at most.
ALONGSIDE_KM = 0.6

# TPD:DEX berth name -> FSRU vessel name. Berths not listed map to themselves.
BERTH_TO_FSRU = {
    "Ain Sokhna - Hoegh Galleon": "HOEGH GALLEON",
    "Ain Sokhna - Energos Eskimo": "ENERGOS ESKIMO",
    "Ain Sokhna - Energos Power": "ENERGOS POWER",
}
EGYPT_IMPORT_BERTHS = list(BERTH_TO_FSRU) + ["Damietta FSRU", "Damietta"]

# Region box used to keep FSRUs and the map extent tight.
REGION_LAT = (27.0, 33.0)
REGION_LON = (28.5, 36.0)

# Words in the destination fields that mean "this cargo is for Egypt's import
# side". Damietta / Idku are deliberately not here: on their own they are
# usually the export plants.
IMPORT_DEST_KEYWORDS = ("SOKHNA", "SUKHNA", "SUEZ GULF", "DAMIETTA FSRU")

STATES = [
    "Waiting to discharge", "Discharging", "Inbound", "Discharged/leaving",
    "Export terminal", "Suez transit", "Other",
]
# Fixed order from the reference categorical palette (dark steps), with a
# marker shape per state so identity never rests on colour alone.
STATE_STYLE = {
    "Waiting to discharge": ("#d95926", "diamond"),
    "Discharging": ("#3987e5", "circle"),
    "Inbound": ("#199e70", "triangle-up"),
    "Discharged/leaving": ("#9085e9", "triangle-down"),
    "Export terminal": ("#c98500", "square"),
    "Suez transit": ("#8b949e", "x"),
    "Other": ("#6e7681", "circle-open"),
}
# Plotly's MapLibre maps only draw a few symbols, so the map uses colour +
# size + a text label; the shapes above are used on the non-map charts.

# --- Helpers ------------------------------------------------------------------


def _now():
    return pd.Timestamp(datetime.now(timezone.utc))


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    """Rename Bloomberg labels and coerce types (xbbg 0.10 returns objects)."""
    df = df.rename(columns=COLUMN_MAP).copy()
    def blank_to_nan(col):
        return col.mask(col.astype(str).str.strip().eq(""))

    for c in NUMERIC:
        if c in df:
            df[c] = pd.to_numeric(blank_to_nan(df[c]), errors="coerce")
    for c in DATETIMES:
        if c in df:
            df[c] = pd.to_datetime(blank_to_nan(df[c]), errors="coerce", utc=True)
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].fillna("").astype(str).str.strip()
    if "imo" in df:
        df["imo"] = df["imo"].astype("Int64")
    return df


def _bsrch(domain, params):
    from xbbg import blp  # imported lazily so the module loads without a terminal

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return blp.bsrch(domain, params)


# --- Pulls --------------------------------------------------------------------


def pull_area_vessels(aoi_days=AOI_DAYS) -> pd.DataFrame:
    df = _bsrch("COMDTY:SHIP", {
        "AOI_ID": AOI_ID, "AOI_SIGNAL": "Within", "AOI_DATES": f"-{aoi_days}:",
        "VESSEL_TYPE_4": "LNG Tanker", "OPERATIONAL_STATUS": "In Service/Commission",
        "OUTPUT": "|".join(AREA_FIELDS),
    })
    if df.empty:
        raise RuntimeError(
            "Area BSRCH came back empty. Either the terminal is not logged in or "
            "a field in AREA_FIELDS is no longer recognised (an unknown field "
            "blanks the whole result).")
    return _clean(df)


def area_presence(imos, max_days=PRESENCE_MAX_DAYS) -> dict:
    """Whole days each ship has been in the polygon without a break.

    Bloomberg only gives *current* positions, but the polygon search can be
    asked about a past window: ``AOI_DATES=-(k+1):-k`` = seen inside on day -k.
    Walk back one day at a time until none of ``imos`` is found any more
    (~3 s per window). Returns {imo: days}; 0 = arrived within the last day,
    ``max_days`` = at least that long.
    """
    todo = {int(i) for i in imos if pd.notna(i)}
    days = {i: 0 for i in todo}
    for k in range(1, max_days + 1):
        if not todo:
            break
        df = _bsrch("COMDTY:SHIP", {
            "AOI_ID": AOI_ID, "AOI_SIGNAL": "Within", "AOI_DATES": f"-{k + 1}:-{k}",
            "VESSEL_TYPE_4": "LNG Tanker", "OUTPUT": "IMO|VESSEL_NAME",
        })
        seen = set(pd.to_numeric(df.iloc[:, 0], errors="coerce").dropna().astype(int)) if len(df) else set()
        for i in list(todo):
            if i in seen:
                days[i] = k
            else:
                todo.discard(i)
    return days


def pull_fsrus() -> pd.DataFrame:
    df = _clean(_bsrch("COMDTY:SHIP", {
        "VESSEL_TYPE_4": FPSO_TYPE, "OPERATIONAL_STATUS": "In Service/Commission",
        "OUTPUT": "|".join(FSRU_FIELDS),
    }))
    keep = (df["capacity_m3"] > 50_000) & df["lat"].between(*REGION_LAT) \
        & df["lon"].between(*REGION_LON)
    out = df[keep].copy()
    out["zone"] = [_zone_of(la, lo) for la, lo in zip(out["lat"], out["lon"])]
    return out.reset_index(drop=True)


def pull_fleet() -> pd.DataFrame:
    fields = [f for f in AREA_FIELDS if f not in ("CARGO_PRODUCT", "BENEFICIAL_OWNER")]
    return _clean(_bsrch("COMDTY:SHIP", {
        "VESSEL_TYPE_4": "LNG Tanker", "OPERATIONAL_STATUS": "In Service/Commission",
        "OUTPUT": "|".join(fields),
    }))


def pull_discharge_history() -> pd.DataFrame:
    df = _bsrch("TPD:DEX", {"BIKEY": IMPORTS_BIKEY})
    df = df[df["Port_Country"].isin(["Egypt", "Jordan"])
            & (df["Visit_Type"] == "Import")].copy()
    out = pd.DataFrame({
        "berth": df["Berth_Name"].astype(str),
        "country": df["Port_Country"].astype(str),
        "arrival": pd.to_datetime(df["Arrival"]),
        "departure": pd.to_datetime(df["Departure"]),
        "stay_days": pd.to_numeric(df["Duration_Ofstay"], errors="coerce"),
        "vessel": df["Vessel_Name"].astype(str),
        "imo": pd.to_numeric(df["Imo"], errors="coerce").astype("Int64"),
        "origin_country": df["Origin_Berthcountry"].astype(str),
        "origin_berth": df["Origin_Berth_Name"].astype(str),
        "qty_t": -pd.to_numeric(df["Qtymtonnes"], errors="coerce"),
    })
    return out.sort_values("arrival").reset_index(drop=True)


# --- Classification -------------------------------------------------------------


def _zone_of(lat, lon):
    if pd.isna(lat) or pd.isna(lon):
        return ""
    best, best_d = "", np.inf
    for z in ZONES:
        d = haversine_km(lat, lon, z.lat, z.lon)
        if d <= z.radius_km and d < best_d:
            best, best_d = z.name, d
    return best


def _is_import_dest(row) -> bool:
    text = f"{row.get('dest', '')} {row.get('dest_raw', '')} {row.get('arrival_port', '')}".upper()
    return any(k in text for k in IMPORT_DEST_KEYWORDS)


def _bound_for_egypt(row) -> bool:
    if _is_import_dest(row):
        return True
    return "EGYPT" in str(row.get("dest_country", "")).upper() \
        and not any(k in str(row.get("dest", "")).upper() for k in ("DAMIETTA", "IDKU", "PORT SAID"))


def _suez_side(lat, lon) -> str:
    """Where a ship outside the zones sits relative to the canal."""
    if pd.isna(lat) or pd.isna(lon):
        return ""
    if lat >= 31.15:
        return "North of Suez (Med)"
    if 29.9 <= lat < 31.15 and 32.15 <= lon <= 32.7:
        return "Suez Canal"
    return "Gulf of Suez / Red Sea"


def _declares_port_said_only(row) -> bool:
    """AIS destination is Port Said / plain Egypt: not cleared to a terminal yet."""
    raw = f"{row.get('dest_raw', '')} {row.get('dest', '')}".upper()
    return ("PORT SAID" in raw or raw.strip() in ("EGYPT", "EG")) \
        and not any(k in raw for k in ("DAMIETTA", "IDKU"))


def classify_area(area: pd.DataFrame, fsrus: pd.DataFrame, now=None,
                  hist: pd.DataFrame | None = None, recent_days=AOI_DAYS + 3,
                  presence: dict | None = None) -> pd.DataFrame:
    """Add zone, nearest FSRU, distance and a delay-relevant state per vessel.

    ``hist`` (TPD:DEX discharges) catches ships that discharged in Egypt and
    have already left: Bloomberg often blanks their ARRIVAL_PORT once they sail.
    ``presence`` ({imo: days in the polygon}, from ``area_presence``) turns a
    laden Ain Sokhna cargo that has been sitting in the area -- typically off
    Port Said waiting for Suez clearance -- into "Waiting to discharge".
    """
    presence = presence or {}
    now = now or _now()
    recent_dischargers = {}
    if hist is not None and not hist.empty:
        cut = now.tz_localize(None).normalize() - timedelta(days=recent_days)
        r = hist[hist["departure"] >= cut]
        recent_dischargers = dict(zip(r["imo"], r["berth"]))
    df = area.copy()
    df["zone"] = [_zone_of(la, lo) for la, lo in zip(df["lat"], df["lon"])]
    df["laden"] = df["cargo_status"].str.lower().eq("laden")

    df["nearest_fsru"], df["fsru_km"] = "", np.nan
    if not fsrus.empty:
        d = haversine_km(df["lat"].values[:, None], df["lon"].values[:, None],
                         fsrus["lat"].values[None, :], fsrus["lon"].values[None, :])
        idx = np.nanargmin(np.where(np.isnan(d), np.inf, d), axis=1)
        df["nearest_fsru"] = fsrus["name"].values[idx]
        df["fsru_km"] = d[np.arange(len(df)), idx]

    df["days_in_area"] = pd.to_numeric(
        pd.Series([presence.get(int(i)) if pd.notna(i) else None for i in df["imo"]],
                  index=df.index, dtype="object"), errors="coerce")
    states, notes, where = [], [], []
    for _, r in df.iterrows():
        role = ZONE_BY_NAME[r["zone"]].role if r["zone"] else ""
        nav = r["nav_status"].lower()
        egypt_bound = _bound_for_egypt(r)
        side = _suez_side(r["lat"], r["lon"])
        in_area = r["days_in_area"] if pd.notna(r["days_in_area"]) else 0
        # Waiting short of the terminal: laden, for Ain Sokhna (or not yet
        # cleared past "Port Said"), and in the area too long to be steaming in.
        suez_wait = bool(r["laden"] and role not in ("import", "export") and (
            (_is_import_dest(r) and in_area >= WAIT_MIN_DAYS_DECLARED)
            or (_declares_port_said_only(r) and side == "North of Suez (Med)"
                and in_area >= WAIT_MIN_DAYS_UNDECLARED)))
        where.append(r["zone"] if role == "import" else (side if suez_wait else ""))
        if suez_wait:
            states.append("Waiting to discharge")
            if not _is_import_dest(r):
                notes.append(f"{side}: declares {r['dest_raw'] or r['dest']}, probably Ain Sokhna")
            elif side == "Suez Canal":
                notes.append("Suez Canal: cleared for Ain Sokhna, transiting after waiting")
            else:
                notes.append(f"{side}: awaiting Suez clearance / berth slot")
            continue
        if role == "import":
            if r["laden"] and (r["fsru_km"] <= ALONGSIDE_KM or nav.startswith("moored")):
                states.append("Discharging"); notes.append(f"alongside {r['nearest_fsru']}")
            elif r["laden"]:
                states.append("Waiting to discharge"); notes.append(nav)
            else:
                states.append("Discharged/leaving"); notes.append("ballast in import zone")
        elif role == "export":
            states.append("Export terminal")
            notes.append("ballast: waiting to load" if not r["laden"] else "laden at export side")
        elif role == "canal":
            if r["laden"] and _is_import_dest(r):
                states.append("Inbound"); notes.append("via Suez")
            else:
                states.append("Suez transit"); notes.append(r["dest"] or r["dest_raw"])
        else:
            if r["laden"] and egypt_bound:
                states.append("Inbound"); notes.append("in polygon, en route")
            elif not r["laden"] and r["imo"] in recent_dischargers:
                states.append("Discharged/leaving"); notes.append(f"left {recent_dischargers[r['imo']]}")
            elif not r["laden"] and ("EGYPT" in r["arrival_port"].upper()
                                     or "JORDAN" in r["arrival_port"].upper()):
                states.append("Discharged/leaving"); notes.append("left the area")
            else:
                states.append("Other"); notes.append(r["dest"] or r["dest_raw"])
    df["state"], df["note"], df["waiting_at"] = states, notes, where

    # Start of the wait. In an import zone: Bloomberg's ARRIVAL_TIME, the
    # arrival into the declared port area. Short of the terminal (off Port Said,
    # in the canal): the day the ship entered the polygon, because ARRIVAL_TIME
    # only moves once it is cleared and starts the transit.
    queued = df["state"].isin(["Waiting to discharge", "Discharging"])
    short = queued & df["waiting_at"].isin(SHORT_OF_TERMINAL)
    area_start = now.normalize() - pd.to_timedelta(df["days_in_area"].fillna(0), unit="D")
    ws = pd.to_datetime(df["arrival_time"], utc=True).where(~short, area_start)
    df["wait_start"] = pd.to_datetime(ws.where(queued), utc=True)
    df["days_in_port"] = (now - df["wait_start"]).dt.total_seconds() / 86400
    df["hours_since_seen"] = (now - df["last_seen"]).dt.total_seconds() / 3600
    return df


def inbound_cargoes(fleet: pd.DataFrame, area_cls: pd.DataFrame, now=None) -> pd.DataFrame:
    """Vessels outside the import zones that have declared an Egyptian import
    destination: laden ones are the queue, ballast ones are loading for Egypt."""
    now = now or _now()
    f = fleet.copy()
    f = f[f.apply(_bound_for_egypt, axis=1)
          | f["dest_country"].str.contains("Jordan", na=False) & f["dest"].str.contains("Aqaba", case=False, na=False)]
    in_zone = set(area_cls.loc[area_cls["state"].isin(["Waiting to discharge", "Discharging"]), "imo"])
    f = f[~f["imo"].isin(in_zone)].copy()
    f["laden"] = f["cargo_status"].str.lower().eq("laden")
    f["terminal"] = np.where(f["dest"].str.contains("Aqaba", case=False, na=False),
                             "Aqaba (Jordan)", "Ain Sokhna")
    f["eta_days"] = (f["eta"] - now).dt.total_seconds() / 86400
    f["eta_stale"] = f["eta_days"] < -0.5
    f["dist_km"] = haversine_km(f["lat"], f["lon"],
                                ZONE_BY_NAME["Ain Sokhna"].lat, ZONE_BY_NAME["Ain Sokhna"].lon)
    f["kind"] = np.where(f["laden"], "Laden inbound", "Ballast - loading for Egypt")
    return f.sort_values("eta").reset_index(drop=True)


def apply_lineup(area_cls: pd.DataFrame, lineup: pd.DataFrame, now=None) -> pd.DataFrame:
    """Overlay the agents' line-up on the AIS states.

    A ship the line-up has alongside an FSRU (ETD today or later) is
    "Discharging" at that FSRU whatever its AIS distance says; a waiting ship
    the line-up has allocated gets that FSRU in its note.
    """
    now = now or _now()
    df = area_cls.copy()
    df["lineup_fsru"], df["lineup_section"], df["lineup_etb"] = "", "", pd.NaT
    if lineup is None or lineup.empty:
        return df
    today = now.tz_localize(None).normalize()
    by_imo = lineup.dropna(subset=["imo"]).drop_duplicates("imo").set_index("imo")
    fresh = lineup["report_date"].notna().any() and (today - lineup["report_date"].max()).days <= 2
    for i, r in df.iterrows():
        # A ship counted as waiting only on the "declares Port Said" inference,
        # which a current line-up does not list, is not an Egypt cargo after all.
        if (fresh and r["state"] == "Waiting to discharge" and r["waiting_at"] in SHORT_OF_TERMINAL
                and not _is_import_dest(r) and r["imo"] not in by_imo.index):
            df.at[i, "state"] = "Suez transit"
            df.at[i, "note"] = (f"{r['waiting_at']}: {r['days_in_port']:.1f} d in area declaring "
                                f"'{r['dest_raw'] or r['dest']}', but not in the line-up")
            df.at[i, "waiting_at"], df.at[i, "wait_start"], df.at[i, "days_in_port"] = "", pd.NaT, np.nan
            continue
        if pd.isna(r["imo"]) or r["imo"] not in by_imo.index:
            continue
        x = by_imo.loc[r["imo"]]
        df.at[i, "lineup_fsru"] = x["fsru"] or "not confirmed"
        df.at[i, "lineup_section"] = el.SECTION_LABEL.get(x["section"], x["section"])
        df.at[i, "lineup_etb"] = x["berthing"]
        if x["section"] == "alongside" and (pd.isna(x["departure"]) or x["departure"] >= today) and r["laden"]:
            if r["state"] != "Discharging":
                atb = "" if pd.isna(x["berthing"]) else f" since {x['berthing']:%d-%b}"
                df.at[i, "note"] = f"alongside {x['fsru']}{atb} per line-up (AIS: {r['state'].lower()})"
            df.at[i, "state"] = "Discharging"
            df.at[i, "nearest_fsru"] = x["fsru"]
            if pd.isna(df.at[i, "wait_start"]):
                df.at[i, "wait_start"] = r["arrival_time"]
        elif r["state"] == "Waiting to discharge" and x["section"] != "alongside":
            etb = "ETB TBC" if pd.isna(x["berthing"]) else f"ETB {x['berthing']:%d-%b}"
            df.at[i, "note"] = f"{r['note']} · line-up: {x['fsru'] or 'FSRU not confirmed'}, {etb}"
    return df


UNDECLARED_RADIUS_KM = 2500  # roughly: the Med east of Sicily, and the Red Sea


def undeclared_nearby(fleet: pd.DataFrame, area_cls: pd.DataFrame,
                      radius_km=UNDECLARED_RADIUS_KM) -> pd.DataFrame:
    """Laden carriers with no real destination ("FOR ORDERS", blank, region
    names) within ``radius_km`` of Ain Sokhna. Not a forecast of Egypt
    cargoes -- the pool a late Egyptian tender could draw on."""
    z = ZONE_BY_NAME["Ain Sokhna"]
    f = fleet[fleet["cargo_status"].str.lower().eq("laden")].copy()
    f["dist_km"] = haversine_km(f["lat"], f["lon"], z.lat, z.lon)
    # Judge on the raw AIS text: the normalised country is often "Unknown" for
    # real destinations it cannot parse (e.g. "FSRU SAROS,TURKEY").
    raw = f["dest_raw"].str.upper().str.strip()
    vague = raw.eq("") | raw.str.contains("ORDER", na=False) | raw.isin(["MED", "EAST MED", "RED SEA", "TBA", "TBN"])
    fresh = (_now() - f["last_seen"]).dt.total_seconds() < 3 * 86400
    f = f[vague & fresh & (f["dist_km"] <= radius_km) & ~f.apply(_bound_for_egypt, axis=1)]
    f = f[~f["imo"].isin(area_cls.loc[area_cls["state"].ne("Other"), "imo"])]
    return f.sort_values("dist_km").reset_index(drop=True)


# --- Berth statistics and queue forecast ----------------------------------------


def berth_stats(hist: pd.DataFrame, now=None, window_days=60) -> pd.DataFrame:
    now = (now or _now()).tz_localize(None).normalize()
    rows = []
    for berth, g in hist.groupby("berth"):
        g = g.sort_values("arrival")
        recent = g[g["arrival"] >= now - timedelta(days=window_days)]
        gaps = recent["arrival"].diff().dt.days.dropna()
        rows.append({
            "berth": berth,
            "fsru": BERTH_TO_FSRU.get(berth, berth),
            "country": g["country"].iloc[0],
            "cargoes_30d": int((g["arrival"] >= now - timedelta(days=30)).sum()),
            "cargoes_60d": int(len(recent)),
            "cargoes_total": int(len(g)),
            "last_arrival": g["arrival"].max(),
            "last_departure": g["departure"].max(),
            "days_since_last_cargo": (now - g["departure"].max()).days,
            "median_stay_days": recent["stay_days"].median() if len(recent) else g["stay_days"].median(),
            "cycle_days_60d": gaps.median() if len(gaps) else np.nan,
            "cycle_days_best": g["arrival"].diff().dt.days.rolling(5).median().min(),
        })
    out = pd.DataFrame(rows)
    out["active"] = out["cargoes_60d"] > 0
    return out.sort_values(["country", "berth"]).reset_index(drop=True)


def forecast_queue(area_cls, inbound, stats, now=None, horizon_days=30,
                   cycle_override=None, probe_days=(0, 7, 14), lineup=None, lineup_fsrus=None):
    """First-come-first-served queue over the active Egypt import berths.

    Returns (queue table, {probe day: expected wait for a cargo arriving then},
    berth table with next-free time). cycle_override (days) replaces each
    berth's observed cadence -- e.g. the best demonstrated cadence, to ask
    "what if send-out went back to summer rates".

    With the agents' line-up (``lineup`` = ``egypt_lineup.attach_bloomberg``
    rows): FSRUs it reports out of service are dropped; a ship it has alongside
    holds its FSRU until max(ETD, ATB + cycle); allocated ships go to their
    allocated FSRU, not the first free one; an official ETB replaces the model
    start; its ETA replaces the AIS ETA; allocated ships AIS does not show as
    bound for Egypt are added.
    """
    now = now or _now()
    now_n = now.tz_localize(None)
    today = now_n.normalize()
    lu = lineup[el.ain_sokhna(lineup)] if lineup is not None and not lineup.empty else pd.DataFrame()
    berths = stats[stats["active"] & stats["berth"].isin(EGYPT_IMPORT_BERTHS)].copy()
    if lineup_fsrus is not None and not lineup_fsrus.empty:
        oos = set(lineup_fsrus.loc[~lineup_fsrus["in_service"].astype(bool), "fsru"])
        berths = berths[~berths["fsru"].isin(oos)]
    if berths.empty:
        return pd.DataFrame(), {}, berths
    cyc = berths["cycle_days_60d"].fillna(berths["cycle_days_60d"].median()).clip(2, 20)
    if cycle_override is not None:
        cyc = pd.Series(cycle_override, index=berths.index)
    berths["cycle_used"] = cyc
    # History has day resolution: a berth is next free one cycle after its last
    # cargo arrived.
    berths["free_at"] = berths["last_arrival"] + pd.to_timedelta(berths["cycle_used"], unit="D")

    # Line-up: the ship alongside holds its FSRU until it sails, and the next
    # cargo cannot come before one send-out cycle after it berthed.
    handled = set()
    if not lu.empty:
        for _, r in lu[lu["section"].eq("alongside")].iterrows():
            m = berths["fsru"].eq(r["fsru"])
            dep = r["departure"] if pd.notna(r["departure"]) else today + timedelta(days=1)
            if not m.any() or dep < today:
                continue
            i = berths.index[m][0]
            atb = r["berthing"] if pd.notna(r["berthing"]) else today
            berths.at[i, "free_at"] = max(dep + timedelta(hours=12),
                                          atb + timedelta(days=berths.at[i, "cycle_used"]))
            handled.add(r["fsru"])

    # A ship alongside right now occupies its FSRU's berth from today.
    for _, r in area_cls[area_cls["state"].eq("Discharging")].iterrows():
        m = berths["fsru"].eq(r["nearest_fsru"])
        if m.any() and r["nearest_fsru"] not in handled:
            i = berths.index[m][0]
            start = min(now_n, berths.at[i, "free_at"]) if berths.at[i, "last_arrival"] < now_n - timedelta(days=2) else berths.at[i, "last_arrival"]
            berths.at[i, "free_at"] = max(berths.at[i, "free_at"], start + timedelta(days=berths.at[i, "cycle_used"]))

    waiting = area_cls[area_cls["state"].eq("Waiting to discharge")
                       & area_cls["waiting_at"].isin(("Ain Sokhna",) + SHORT_OF_TERMINAL)]
    # A ship still north of the canal cannot berth before it has transited.
    transit = {"North of Suez (Med)": SUEZ_TRANSIT_DAYS, "Suez Canal": SUEZ_TRANSIT_DAYS / 2}
    q = [{"name": r["name"], "imo": r["imo"],
          "source": "waiting" if r["waiting_at"] == "Ain Sokhna" else f"waiting ({r['waiting_at']})",
          "ready": (r["wait_start"].tz_localize(None) if pd.notna(r["wait_start"]) else now_n),
          "earliest": now_n + timedelta(days=transit.get(r["waiting_at"], 0))}
         for _, r in waiting.iterrows()]
    inb = inbound[inbound["laden"] & inbound["terminal"].eq("Ain Sokhna")
                  & ~inbound["eta_stale"] & inbound["eta_days"].le(horizon_days)]
    q += [{"name": r["name"], "imo": r["imo"], "source": "inbound",
           "ready": r["eta"].tz_localize(None)} for _, r in inb.iterrows()]
    q += [{"name": r["name"], "imo": r["imo"], "source": "inbound (via Suez/area)",
           "ready": now_n} for _, r in area_cls[area_cls["state"].eq("Inbound")].iterrows()
          if r["imo"] not in set(inb["imo"])]
    # Line-up: fixed FSRU, official ETB, agents' ETA; add allocated ships AIS missed.
    if not lu.empty:
        wait_lu = lu[lu["section"].ne("alongside")]
        rows = {r["imo"]: r for _, r in wait_lu.iterrows() if pd.notna(r["imo"])}
        for it in q:
            r = rows.get(it["imo"])
            if r is None:
                continue
            it["fsru"] = r["fsru"] or None
            it["etb"] = r["berthing"]
            if it["source"] == "inbound" and pd.notna(r["arrival"]):
                it["ready"] = r["arrival"]
            it["source"] += " · line-up"
        have = {it["imo"] for it in q}
        for _, r in wait_lu.iterrows():
            if pd.notna(r["imo"]) and r["imo"] in have:
                continue
            ais_eta = r.get("ais_eta")
            ais_eta = ais_eta.tz_localize(None) if pd.notna(ais_eta) else pd.NaT
            if pd.notna(ais_eta) and ais_eta < now_n - timedelta(hours=12):
                ais_eta = pd.NaT  # a past AIS ETA is a previous voyage's, not this one
            ready = r["arrival"] if pd.notna(r["arrival"]) else ais_eta
            if pd.isna(ready):
                continue  # ETA TBC and no usable AIS ETA: listed in the line-up section only
            q.append({"name": r["bbg_name"] or r["vessel"], "imo": r["imo"], "source": "line-up only",
                      "ready": ready, "fsru": r["fsru"] or None, "etb": r["berthing"]})
    queue = pd.DataFrame(q)

    def simulate(items):
        free = berths.set_index("fsru")["free_at"].to_dict()
        cycle = berths.set_index("fsru")["cycle_used"].to_dict()
        res = []
        for it in sorted(items, key=lambda x: x["ready"]):
            b = it.get("fsru") if it.get("fsru") in free else min(free, key=free.get)
            start = max(it["ready"], free[b], now_n, it.get("earliest", now_n))
            if pd.notna(it.get("etb", pd.NaT)):
                start = max(it["etb"], it.get("earliest", now_n))  # official berthing date
            free[b] = start + timedelta(days=cycle[b])
            res.append({**it, "berth": b, "start": start,
                        "wait_days": (start - it["ready"]).total_seconds() / 86400,
                        "wait_from_now_days": (start - max(it["ready"], now_n)).total_seconds() / 86400})
        return pd.DataFrame(res)

    out = simulate(q) if q else pd.DataFrame(
        columns=["name", "imo", "source", "ready", "berth", "start", "wait_days", "wait_from_now_days"])
    probes = {}
    for d in probe_days:
        probe = {"name": "__probe__", "imo": None, "source": "probe",
                 "ready": now_n + timedelta(days=d, seconds=1)}
        r = simulate(q + [probe])
        probes[d] = float(r.loc[r["name"].eq("__probe__"), "wait_from_now_days"].iloc[0])
    return out, probes, berths


# --- Summary --------------------------------------------------------------------


def lineup_facts(lu: "el.Lineup", lineup: pd.DataFrame, fsrus: pd.DataFrame, now=None,
                 area_cls: pd.DataFrame | None = None) -> dict:
    """Headline numbers and plain-language findings from the line-up vs AIS."""
    now = now or _now()
    if lu is None or lu.empty:
        return {"lineup_report_date": "", "lineup_file": "", "findings": [
            f"No line-up file found in {el.LINEUP_DIR}."]}
    today = now.tz_localize(None).normalize()
    rows, fs = lineup, lu.fsrus
    age = (today - lu.report_date).days if pd.notna(lu.report_date) else np.nan
    out = []
    if pd.notna(age) and age > 2:
        out.append(f"<b>Line-up is {age} days old</b> (report of {lu.report_date:%d-%b}): newer moves are AIS-only.")
    for n in lu.notices:
        out.append(f"Notice - {n}")
    draft = dict(zip(fsrus["name"], fsrus["draft_pct"])) if not fsrus.empty else {}
    # The send-out tell: FSRU free, an allocated ship already there, no berthing date.
    idle = []
    for _, f in fs[fs["in_service"].astype(bool) & fs["alongside"].eq("")].iterrows():
        w = rows[rows["fsru"].eq(f["fsru"]) & rows["section"].eq("awaiting")
                 & (rows["arrival"] <= lu.report_date)]
        for _, r in w.iterrows():
            idle.append(f["fsru"])
            dr = draft.get(f["fsru"])
            out.append(f"<b>{f['fsru']} has no ship alongside, yet {r['vessel']} (allocated to it, arrived "
                       f"{r['arrival']:%d-%b}) has no berthing date ({r['berthing_raw'] or 'ETB ' + format(r['berthing'], '%d-%b')})</b>. "
                       f"The FSRU is not ready to take a cargo: send-out / tank space is the constraint"
                       f"{'' if dr is None or pd.isna(dr) else f' (draft {dr:.0f}%)'}. The queue model "
                       f"cannot see this and will show it berthing as soon as the berth is free.")
    for _, r in rows.iterrows():
        if r["section"] == "alongside" or pd.isna(r["arrival"]) or pd.isna(r["ais_eta"]) or r["arrival"] <= lu.report_date:
            continue
        if r["ais_eta"] < now - pd.Timedelta(hours=12):
            continue  # a past AIS ETA belongs to a previous voyage: nothing to compare
        diff = (r["ais_eta"].tz_localize(None).normalize() - r["arrival"]).days
        if abs(diff) >= 2:
            out.append(f"ETA mismatch for {r['vessel']}: line-up {r['arrival']:%d-%b}, AIS {r['ais_eta']:%d-%b} "
                       f"({'AIS later' if diff > 0 else 'AIS earlier'} by {abs(diff)} d).")
    # The other way round: ships the AIS view queues for Ain Sokhna that the
    # agents do not list. Usually a cargo whose AIS destination is misleading.
    if area_cls is not None and not area_cls.empty:
        listed = set(rows["imo"].dropna())
        q = area_cls[area_cls["state"].isin(["Waiting to discharge", "Discharging"])
                     & ~area_cls["imo"].isin(listed) & ~area_cls["waiting_at"].eq("Aqaba (Jordan)")]
        for _, r in q.iterrows():
            out.append(f"<b>{r['name']} is not in the line-up</b>, though AIS has it {r['state'].lower()} "
                       f"({r['waiting_at'] or r['zone']}, {r['days_in_port']:.1f} d, AIS destination "
                       f"'{r['dest_raw'] or r['dest']}'). Treat it as unconfirmed for Egypt.")
    for _, r in rows[rows["bbg_name"].eq("")].iterrows():
        out.append(f"{r['vessel']} ({r['fsru'] or 'unconfirmed'}) not found in Bloomberg: check the spelling.")
    for _, r in rows[rows["arrival"].isna() & rows["section"].ne("alongside")].iterrows():
        stale = pd.notna(r["ais_eta"]) and r["ais_eta"] < now - pd.Timedelta(hours=12)
        eta = "" if pd.isna(r["ais_eta"]) else (
            f"; AIS ETA {r['ais_eta']:%d-%b}{' (stale, previous voyage)' if stale else ''}, "
            f"AIS destination '{r['ais_dest']}' - not in the queue model until it has a date")
        out.append(f"{r['vessel']} allocated to {r['fsru'] or 'an unconfirmed FSRU'} with ETA TBC{eta}.")
    return {
        "lineup_report_date": "" if pd.isna(lu.report_date) else lu.report_date.strftime("%Y-%m-%d"),
        "lineup_file": lu.path.name if lu.path else "",
        "lineup_age_days": age,
        "lineup_alongside": int(rows["section"].eq("alongside").sum()),
        "lineup_allocated": int(rows["section"].eq("awaiting").sum()),
        "lineup_unconfirmed": int(rows["section"].eq("expected").sum()),
        "fsru_out_of_service": "; ".join(fs.loc[~fs["in_service"].astype(bool), "fsru"]),
        "fsru_idle_with_ship_waiting": "; ".join(dict.fromkeys(idle)),
        "findings": out,
    }


def build_summary(area_cls, fsrus, inbound, stats, queue, probes, probes_fast, now=None,
                  undeclared=None):
    now = now or _now()
    st = area_cls["state"].value_counts()
    waiting = area_cls[area_cls["state"].eq("Waiting to discharge")]
    inb7 = inbound[inbound["laden"] & inbound["eta_days"].between(-0.5, 7)]
    inb14 = inbound[inbound["laden"] & inbound["eta_days"].between(-0.5, 14)]
    egypt = stats[stats["berth"].isin(EGYPT_IMPORT_BERTHS)]
    active = egypt[egypt["active"]]
    cyc = active["cycle_days_60d"].median()
    cap_per_week = (7 / active["cycle_days_60d"]).sum() if len(active) else np.nan
    return {
        "snapshot_utc": now.strftime("%Y-%m-%d %H:%M"),
        "waiting": int(st.get("Waiting to discharge", 0)),
        "waiting_short_of_terminal": int(waiting["waiting_at"].isin(SHORT_OF_TERMINAL).sum()),
        "discharging": int(st.get("Discharging", 0)),
        "inbound_in_area": int(st.get("Inbound", 0)),
        "discharged_leaving": int(st.get("Discharged/leaving", 0)),
        "export_terminal": int(st.get("Export terminal", 0)),
        "suez_transit": int(st.get("Suez transit", 0)),
        "max_wait_so_far_days": float(waiting["days_in_port"].max()) if len(waiting) else 0.0,
        "longest_waiter": (waiting.loc[waiting["days_in_port"].idxmax(), "name"]
                           if len(waiting) and waiting["days_in_port"].notna().any() else ""),
        "laden_inbound_7d": int(len(inb7)),
        "laden_inbound_14d": int(len(inb14)),
        "ballast_loading_for_egypt": int((~inbound["laden"]).sum()),
        "laden_undeclared_nearby": 0 if undeclared is None else int(len(undeclared)),
        "active_fsrus": int(len(active)),
        "cargoes_last_30d": int(egypt["cargoes_30d"].sum()),
        "median_cycle_days": float(cyc) if pd.notna(cyc) else np.nan,
        "berth_capacity_per_week": float(cap_per_week),
        "expected_wait_arrive_today": probes.get(0, np.nan),
        "expected_wait_arrive_7d": probes.get(7, np.nan),
        "expected_wait_arrive_14d": probes.get(14, np.nan),
        "expected_wait_today_summer_cadence": probes_fast.get(0, np.nan),
        "fsru_fill_pct": "; ".join(f"{r['name']} {r['draft_pct']:.0f}% "
                                   f"({'live' if r['hours_since_seen'] < 24 else 'AIS ' + str(int(r['hours_since_seen'] / 24)) + 'd stale'})"
                                   for _, r in fsrus.iterrows() if pd.notna(r["draft_pct"])),
    }


def delay_signal(summary) -> tuple[str, str]:
    """Plain-language verdict with a status colour (good/warning/serious/critical)."""
    w0, w7, waiting = summary["expected_wait_arrive_today"], summary["expected_wait_arrive_7d"], summary["waiting"]
    seen = summary["max_wait_so_far_days"]
    worst = np.nanmax([w0, w7, seen])
    suez = summary.get("waiting_short_of_terminal", 0)
    if suez and worst >= 5:
        return "critical", (f"Multi-day delays: {suez} cargo{'es' if suez > 1 else ''} held short of "
                            f"Ain Sokhna, longest wait {seen:.0f} d")
    if worst >= 5 or waiting >= 3:
        return "critical", "Queue building: expect multi-day discharge delays"
    if worst >= 2 or waiting >= 2:
        return "serious", "Delays likely: ships already waiting, berths tight"
    if worst >= 0.5 or waiting >= 1:
        return "warning", "Minor delays: a ship is waiting, but berths are turning over"
    return "good", "No delay signal"


STATUS_HEX = {"good": "#0ca30c", "warning": "#fab219", "serious": "#ec835a", "critical": "#d03b3b"}

# --- Figures ----------------------------------------------------------------------


def _circle(lat, lon, r_km, n=72):
    t = np.linspace(0, 2 * np.pi, n)
    return (lat + (r_km / 111.0) * np.sin(t),
            lon + (r_km / (111.0 * np.cos(np.radians(lat)))) * np.cos(t))


def _vessel_hover(df):
    def fmt(r):
        cargo = f"{r['cargo_t']:,.0f} t" if pd.notna(r.get("cargo_t")) else "-"
        wait = (f"<br>Waiting {r['days_in_port']:.1f} d"
                f"{' at ' + r['waiting_at'] if r.get('waiting_at') else ''}"
                if pd.notna(r.get("days_in_port")) else "")
        if pd.notna(r.get("days_in_area")):
            wait += f"<br>In {AOI_NAME}: {r['days_in_area']:.0f}+ d"
        eta = f"<br>ETA: {r['eta']:%d-%b %H:%M}" if pd.notna(r.get("eta")) else ""
        return (f"<b>{r['name']}</b> ({r['state']})<br>{r['nav_status']} | {r['cargo_status']} "
                f"| draft {r['draft_pct']:.0f}%<br>Cargo: {cargo}<br>Dest: {r['dest'] or r['dest_raw']}"
                f"{eta}{wait}<br>Arrived: {r['arrival_port'] or '-'} "
                f"{'' if pd.isna(r['arrival_time']) else r['arrival_time'].strftime('%d-%b %H:%M')}"
                f"<br>Last seen: {r['last_seen']:%d-%b %H:%M} UTC")
    return [fmt(r) for _, r in df.iterrows()]


def plot_vessel_map(area_cls, fsrus, inbound, center=(30.4, 32.3), zoom=5.6,
                    title="LNG carriers around Egypt"):
    fig = go.Figure()
    for z in ZONES:
        la, lo = _circle(z.lat, z.lon, z.radius_km)
        fig.add_trace(go.Scattermap(lat=la, lon=lo, mode="lines", hoverinfo="skip",
                                    line=dict(width=1, color="#484f58"), showlegend=False))
        # A text-only trace has no marker size, which MapLibre turns into a
        # NaN text offset and drops the layer: give it an invisible marker.
        fig.add_trace(go.Scattermap(lat=[z.lat + z.radius_km / 111], lon=[z.lon], mode="markers+text",
                                    marker=dict(size=1, color="#8b949e", opacity=0),
                                    text=[z.name], textfont=dict(color="#8b949e", size=11),
                                    textposition="top center", hoverinfo="skip", showlegend=False))
    # MapLibre text layers break (NaN text-offset) when marker size is an
    # array, so laden (large) and ballast (small) go in separate traces that
    # share one legend entry per state.
    for state in STATES:
        d = area_cls[area_cls["state"].eq(state)]
        if d.empty:
            continue
        color, _ = STATE_STYLE[state]
        first = True
        for laden, size in ((True, 15), (False, 9)):
            dd = d[d["laden"].eq(laden)]
            if dd.empty:
                continue
            fig.add_trace(go.Scattermap(
                lat=dd["lat"], lon=dd["lon"], mode="markers+text",
                marker=dict(size=size, color=color),
                text=dd["name"], textposition="bottom right",
                textfont=dict(color="#c9d1d9", size=10),
                hovertext=_vessel_hover(dd), hoverinfo="text",
                legendgroup=state, showlegend=first, name=f"{state} ({len(d)})"))
            first = False
    # Inbound cargoes that are outside the polygon still belong on the map.
    out = inbound[~inbound["imo"].isin(area_cls["imo"])]
    if not out.empty:
        color, _ = STATE_STYLE["Inbound"]
        fig.add_trace(go.Scattermap(
            lat=out["lat"], lon=out["lon"], mode="markers+text",
            marker=dict(size=12, color=color, opacity=0.7),
            text=out["name"], textposition="bottom right", textfont=dict(color="#c9d1d9", size=10),
            hovertext=[f"<b>{r['name']}</b> ({r['kind']})<br>Dest: {r['dest'] or r['dest_raw']}<br>"
                       f"ETA: {'' if pd.isna(r['eta']) else r['eta'].strftime('%d-%b %H:%M')}"
                       f"{' (stale)' if r['eta_stale'] else ''}<br>Cargo: {r['cargo_status']}"
                       for _, r in out.iterrows()],
            hoverinfo="text", name=f"Bound for Egypt, outside area ({len(out)})"))
    if not fsrus.empty:
        fig.add_trace(go.Scattermap(
            lat=fsrus["lat"], lon=fsrus["lon"], mode="markers+text",
            marker=dict(size=20, color="#f0efec"),
            text=fsrus["name"], textposition="top left", textfont=dict(color="#f0efec", size=11),
            hovertext=[f"<b>FSRU {r['name']}</b><br>Draft {r['draft_pct']:.0f}% (fill proxy)<br>"
                       f"Last AIS: {r['last_seen']:%d-%b-%Y}" for _, r in fsrus.iterrows()],
            hoverinfo="text", name="FSRU"))
    fig.update_layout(**dark_layout(
        title=dict(text=title, x=0.01),
        map=dict(style="carto-darkmatter", center=dict(lat=center[0], lon=center[1]), zoom=zoom),
        margin=dict(l=0, r=0, t=40, b=0), height=620,
        legend=dict(bgcolor="rgba(13,17,23,0.8)", x=0.01, y=0.01, font=dict(size=12)),
    ))
    return fig


def plot_berth_timeline(hist, queue, berths, now=None, days_back=60, lineup=None):
    """Gantt of each FSRU berth: past discharges, line-up stays, and the forecast queue."""
    now_n = (now or _now()).tz_localize(None)
    h = hist[hist["berth"].isin(EGYPT_IMPORT_BERTHS)
             & (hist["arrival"] >= now_n - timedelta(days=days_back))].copy()
    h["fsru"] = h["berth"].map(lambda b: BERTH_TO_FSRU.get(b, b))
    order = list(berths["fsru"]) + [f for f in h["fsru"].unique() if f not in set(berths["fsru"])]
    fig = go.Figure()
    # Stays are recorded at day resolution: show at least one day.
    dur = (h["departure"] - h["arrival"]).dt.days.clip(lower=1)
    fig.add_trace(go.Bar(
        y=h["fsru"], x=dur * 86400000, base=h["arrival"], orientation="h",
        marker=dict(color="#3987e5", line=dict(color="#0D1117", width=2)),
        name="Discharged (TPD history)",
        hovertext=[f"<b>{r['vessel']}</b><br>{r['arrival']:%d-%b} to {r['departure']:%d-%b}"
                   f"<br>{r['qty_t']:,.0f} t from {r['origin_country']}" for _, r in h.iterrows()],
        hoverinfo="text"))
    if lineup is not None and not lineup.empty:
        la = lineup[lineup["section"].eq("alongside") & lineup["fsru"].isin(order) & lineup["berthing"].notna()]
        if not la.empty:
            end = la["departure"].fillna(now_n.normalize() + timedelta(days=1))
            fig.add_trace(go.Bar(
                y=la["fsru"], x=((end - la["berthing"]).dt.days.clip(lower=1)) * 86400000, base=la["berthing"],
                orientation="h", marker=dict(color="#9085e9", line=dict(color="#0D1117", width=2)),
                text=la["vessel"], textposition="inside", insidetextanchor="start",
                textfont=dict(color="#f0efec", size=11), name="Alongside (line-up ATB to ETD)",
                hovertext=[f"<b>{r['vessel']}</b> (line-up)<br>ATA {r['arrival']:%d-%b} · ATB {r['berthing']:%d-%b}"
                           f"<br>ETD {'TBC' if pd.isna(r['departure']) else format(r['departure'], '%d-%b')}"
                           for _, r in la.iterrows()],
                hoverinfo="text"))
    if queue is not None and not queue.empty:
        fig.add_trace(go.Bar(
            y=queue["berth"], x=[1.7 * 86400000] * len(queue), base=queue["start"],
            orientation="h",
            marker=dict(color="#d95926", line=dict(color="#0D1117", width=2)),
            text=queue["name"], textposition="inside", insidetextanchor="start",
            textfont=dict(color="#f0efec", size=11),
            name="Forecast slot (queue model)",
            hovertext=[f"<b>{r['name']}</b> ({r['source']})<br>Ready: {r['ready']:%d-%b %H:%M}"
                       f"<br>Forecast start: {r['start']:%d-%b %H:%M}<br>Total wait: {r['wait_days']:.1f} d"
                       for _, r in queue.iterrows()],
            hoverinfo="text"))
    fig.add_vline(x=now_n, line=dict(color="#8b949e", dash="dot", width=1))
    fig.add_annotation(x=now_n, y=1.02, yref="paper", text="now", showarrow=False,
                       font=dict(color="#8b949e", size=11))
    fig.update_layout(**dark_layout(
        title=dict(text="Egypt FSRU berths: past discharges and forecast queue", x=0.01),
        barmode="overlay", height=360, margin=dict(l=140, r=20, t=50, b=40),
        xaxis=dict(type="date", gridcolor="#30363D", linecolor="#30363D"),
        yaxis=dict(categoryorder="array", categoryarray=order[::-1], gridcolor="#30363D"),
        legend=dict(orientation="h", y=-0.15, x=0),
    ))
    return fig


def plot_weekly_discharges(hist, now=None, weeks=16):
    now_n = (now or _now()).tz_localize(None)
    h = hist[hist["berth"].isin(EGYPT_IMPORT_BERTHS)
             & (hist["arrival"] >= now_n - timedelta(weeks=weeks))].copy()
    h["week"] = h["arrival"].dt.to_period("W-SUN").dt.start_time
    h["fsru"] = h["berth"].map(lambda b: BERTH_TO_FSRU.get(b, b))
    piv = h.pivot_table(index="week", columns="fsru", values="vessel", aggfunc="count").fillna(0)
    # Colour follows the FSRU, never its column position.
    colors = {"HOEGH GALLEON": "#3987e5", "ENERGOS ESKIMO": "#199e70",
              "ENERGOS POWER": "#c98500", "Damietta FSRU": "#d55181", "Damietta": "#9085e9"}
    order = [c for c in colors if c in piv.columns] + [c for c in piv.columns if c not in colors]
    fig = go.Figure()
    for c in order:
        fig.add_trace(go.Bar(x=piv.index, y=piv[c], name=c,
                             marker=dict(color=colors.get(c, "#8b949e"),
                                         line=dict(color="#0D1117", width=2)),
                             hovertemplate=f"{c}<br>week of %{{x|%d-%b}}: %{{y:.0f}}<extra></extra>"))
    fig.update_layout(**dark_layout(
        title=dict(text="Egypt cargoes discharged per week, by FSRU", x=0.01),
        barmode="stack", height=360, margin=dict(l=50, r=20, t=50, b=40),
        legend=dict(orientation="h", y=-0.15, x=0),
        yaxis=dict(title="cargoes", gridcolor="#30363D", dtick=1),
    ))
    return fig


# --- HTML ------------------------------------------------------------------------


def _table(df, cols, fmt=None):
    if df is None or df.empty:
        return "<p class='muted'>None.</p>"
    fmt = fmt or {}
    d = df[[c for c in cols if c in df.columns]].copy()
    for c, f in fmt.items():
        if c in d:
            d[c] = d[c].map(lambda v, f=f: "" if pd.isna(v) else f(v))
    return d.to_html(index=False, border=0, classes="tbl", escape=True)


def _dt(v):
    return v.strftime("%d-%b %H:%M")


def _d(v):
    return v.strftime("%d-%b")


def lineup_html(facts, lineup):
    if not facts.get("lineup_file"):
        return "<h2>Agents' FSRU line-up</h2><p class='muted'>" + " ".join(facts.get("findings", [])) + "</p>"
    lu = lineup.copy()
    lu["status"] = lu["section"].map(el.SECTION_LABEL)
    for c in ("arrival", "berthing", "departure"):
        lu[c + "_s"] = [v.strftime("%d-%b") if pd.notna(v) else (raw or "") for v, raw in zip(lu[c], lu[c + "_raw"])]
    lu["ais_eta_s"] = [v.strftime("%d-%b") if pd.notna(v) else "" for v in lu["ais_eta"]]
    lu = lu.rename(columns={"arrival_s": "ATA / ETA", "berthing_s": "ATB / ETB", "departure_s": "ETD",
                            "ais_state": "AIS state", "ais_where": "AIS where", "ais_eta_s": "AIS ETA",
                            "ais_wait_days": "AIS days waiting"})
    tbl = _table(lu, ["fsru", "status", "vessel", "ATA / ETA", "ATB / ETB", "ETD", "qty_cbm", "remarks", "agent",
                      "AIS state", "AIS where", "AIS ETA", "AIS days waiting"],
                 {"qty_cbm": lambda v: f"{v:,.0f}", "AIS days waiting": lambda v: f"{v:.1f}"})
    finds = "".join(f"<li>{x}</li>" for x in facts["findings"])
    return (f"<h2>Agents' FSRU line-up &middot; report of {facts['lineup_report_date']}</h2>"
            f"<p class='muted'>From {facts['lineup_file']} in the Egypt Lineup folder. This is the official "
            f"allocation; the AIS columns are Bloomberg's view of the same ships. Where they disagree on who is "
            f"alongside, the report follows the line-up.</p>"
            + (f"<ul class='story'>{finds}</ul>" if finds else "")
            + f"<div class='scroll'>{tbl}</div>")


def build_html(summary, area_cls, fsrus, inbound, stats, queue, berths, figs, undeclared=None,
               story=None, history_figs=(), episodes=None, n_days=0, lineup_section=""):
    level, verdict = delay_signal(summary)
    s = summary
    story_html = ""
    if story:
        head, *rest = story
        items = "".join(f"<li>{x}</li>" for x in rest)
        story_html = (f"<h2>What changed</h2><p>{head}</p>"
                      + (f"<ul class='story'>{items}</ul>" if items else ""))
    history_html = ""
    if history_figs:
        cards = "".join(f"<div class='card'>{f.to_html(full_html=False, include_plotlyjs=False)}</div>"
                        for f in history_figs)
        ep = _table(episodes, ["name", "terminal", "waited_at", "status", "wait_start", "first_seen_waiting",
                               "last_seen_in_queue", "berth", "berthed", "wait_days"],
                    {"wait_start": _d, "first_seen_waiting": _d, "last_seen_in_queue": _d,
                     "berthed": _d, "wait_days": lambda v: f"{v:.1f}"})
        history_html = (f"<h2>History ({n_days} daily run{'s' if n_days != 1 else ''} recorded)</h2>"
                        f"<div class='hgrid'>{cards}</div>"
                        f"<h3>Queue episodes and realised waits</h3>"
                        f"<p class='muted'>One row per ship per stay in the queue, from the daily vessel log. "
                        f"Realised wait = berth arrival (TPD:DEX, day resolution) minus wait start (port arrival, or the day it entered {AOI_NAME} for ships held north of Suez). waited_at traces where it waited.</p>"
                        f"<div class='scroll'>{ep}</div>")

    def kpi(label, value, sub=""):
        return (f"<div class='kpi'><div class='kl'>{label}</div><div class='kv'>{value}</div>"
                f"<div class='ks'>{sub}</div></div>")

    def wd(v):
        return "n/a" if pd.isna(v) else f"{v:.1f} d"

    kpis = "".join([
        kpi("Waiting to discharge", s["waiting"],
            (f"{s['waiting'] - s.get('waiting_short_of_terminal', 0)} at the terminal · "
             f"{s.get('waiting_short_of_terminal', 0)} short of it (Suez) · longest "
             f"{s['max_wait_so_far_days']:.1f} d ({s.get('longest_waiter', '')})")
            if s["waiting"] else "Ain Sokhna / Aqaba / north of Suez"),
        kpi("Discharging now", s["discharging"], f"{s['active_fsrus']} active FSRUs"),
        kpi("Laden inbound (declared)", f"{s['laden_inbound_7d']} / {s['laden_inbound_14d']}", "ETA ≤7 d / ≤14 d"),
        kpi("Loading for Egypt", s["ballast_loading_for_egypt"], "ballast, Egypt destination"),
        kpi("Laden, no destination", s["laden_undeclared_nearby"],
            f"within {UNDECLARED_RADIUS_KM:,} km: possible late cargoes"),
        kpi(f"Line-up ({s['lineup_report_date'][5:] or 'none'})",
            f"{s.get('lineup_alongside', 0)} / {s.get('lineup_allocated', 0)} / {s.get('lineup_unconfirmed', 0)}",
            "alongside / allocated / FSRU not confirmed"
            + (f" · idle with ship waiting: {s['fsru_idle_with_ship_waiting'].title()}"
               if s.get("fsru_idle_with_ship_waiting") else "")),
        kpi("Cargoes last 30 d", s["cargoes_last_30d"],
            f"capacity ≈ {s['berth_capacity_per_week']:.1f}/wk at recent cadence"),
        kpi("Expected wait (model)", wd(s["expected_wait_arrive_today"]),
            f"arrive in 7 d: {wd(s['expected_wait_arrive_7d'])} · 14 d: {wd(s['expected_wait_arrive_14d'])}"),
    ])
    figs_html = "".join(f"<div class='card'>{f.to_html(full_html=False, include_plotlyjs=False, config={'scrollZoom': False})}</div>"
                        for f in figs)
    area_cols = ["name", "state", "waiting_at", "note", "lineup_fsru", "lineup_section", "lineup_etb", "zone", "nav_status", "cargo_status", "cargo_t",
                 "draft_pct", "dest", "dest_raw", "arrival_port", "arrival_time", "wait_start",
                 "days_in_port", "days_in_area", "nearest_fsru", "fsru_km", "last_seen"]
    area_fmt = {"cargo_t": lambda v: f"{v:,.0f}", "draft_pct": lambda v: f"{v:.0f}%",
                "arrival_time": _dt, "wait_start": _dt, "days_in_port": lambda v: f"{v:.1f}",
                "lineup_etb": _d,
                "days_in_area": lambda v: f"{v:.0f}",
                "fsru_km": lambda v: f"{v:.1f}", "last_seen": _dt}
    area_sorted = area_cls.assign(o=area_cls["state"].map({s_: i for i, s_ in enumerate(STATES)})) \
        .sort_values(["o", "name"])
    return f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Egypt LNG delays</title>
<script src="https://cdn.plot.ly/plotly-3.0.1.min.js"></script>
<style>
 body {{ background:#0D1117; color:#C9D1D9; font-family:sans-serif; margin:12px 16px; }}
 h1 {{ font-size:22px; margin:6px 0; }} h2 {{ font-size:17px; margin:22px 0 8px; }}
 .verdict {{ display:inline-block; padding:6px 12px; border-radius:6px; font-weight:600;
            border:1px solid {STATUS_HEX[level]}; margin:6px 0 12px; }}
 .dot {{ display:inline-block; width:10px; height:10px; border-radius:50%;
        background:{STATUS_HEX[level]}; margin-right:8px; }}
 .kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(180px,1fr)); gap:8px; }}
 .kpi {{ border:1px solid #30363D; border-radius:6px; padding:10px; }}
 .kl {{ color:#8b949e; font-size:12px; }} .kv {{ font-size:26px; font-weight:600; margin:2px 0; }}
 .ks {{ color:#8b949e; font-size:12px; }}
 .card {{ border:1px solid #30363D; border-radius:6px; margin-top:10px; }}
 .tbl {{ border-collapse:collapse; font-size:12px; width:100%; }}
 .tbl th {{ text-align:left; color:#8b949e; border-bottom:1px solid #30363D; padding:4px 6px; }}
 .tbl td {{ border-bottom:1px solid #21262d; padding:4px 6px; }}
 .scroll {{ overflow-x:auto; }} .muted {{ color:#8b949e; font-size:13px; }}
 ul.muted li {{ margin:3px 0; }}
 ul.story {{ margin:4px 0 8px; padding-left:20px; }} ul.story li {{ margin:3px 0; }}
 h3 {{ font-size:15px; margin:16px 0 6px; }}
 .hgrid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(min(420px,100%),1fr)); gap:8px; }}
 .hgrid .card {{ margin-top:0; }}
</style></head><body>
<h1>Egypt LNG discharge delays &middot; {s['snapshot_utc']} UTC</h1>
<div class="verdict"><span class="dot"></span>{level.upper()}: {verdict}</div>
<div class="kpis">{kpis}</div>
<p class="muted">FSRU draft (fill proxy, higher = fuller = less room for the next cargo): {s['fsru_fill_pct'] or 'n/a'}.
 At summer cadence the wait for a ship arriving today would be {wd(s['expected_wait_today_summer_cadence'])}.</p>
{story_html}
{lineup_section}
{figs_html}
{history_html}
<h2>Queue forecast (Ain Sokhna, first come first served)</h2>
<p class="muted">wait_days = total days from arrival to forecast berthing (includes time already spent waiting).</p>
<p class="muted">berth = the line-up's FSRU where it has allocated one, else the first FSRU the model frees up. An official ETB, where given, replaces the model's start.</p>
<div class="scroll">{_table(queue, ["name", "source", "ready", "berth", "start", "wait_days", "wait_from_now_days"],
                            {"ready": _dt, "start": _dt, "wait_days": lambda v: f"{v:.1f}",
                             "wait_from_now_days": lambda v: f"{v:.1f}"})}</div>
<h2>Berths</h2>
<div class="scroll">{_table(stats, ["berth", "country", "active", "cargoes_30d", "cargoes_60d", "last_arrival",
                                    "last_departure", "days_since_last_cargo", "median_stay_days",
                                    "cycle_days_60d", "cycle_days_best"],
                            {"last_arrival": _d, "last_departure": _d,
                             "median_stay_days": lambda v: f"{v:.1f}", "cycle_days_60d": lambda v: f"{v:.1f}",
                             "cycle_days_best": lambda v: f"{v:.1f}"})}</div>
<h2>Vessels in {AOI_NAME} (seen in the last {AOI_DAYS} days)</h2>
<p class="muted">days_in_port = days waiting so far (from wait_start). days_in_area = whole days in {AOI_NAME} without a break
 (checked back up to {PRESENCE_MAX_DAYS} days, so {PRESENCE_MAX_DAYS} means "at least").</p>
<div class="scroll">{_table(area_sorted, area_cols, area_fmt)}</div>
<h2>Declared for Egypt, not yet arrived</h2>
<div class="scroll">{_table(inbound, ["name", "kind", "terminal", "dest_raw", "eta", "eta_days", "eta_stale",
                                      "cargo_t", "draft_pct", "dist_km", "last_seen"],
                            {"eta": _dt, "eta_days": lambda v: f"{v:.1f}", "cargo_t": lambda v: f"{v:,.0f}",
                             "draft_pct": lambda v: f"{v:.0f}%", "dist_km": lambda v: f"{v:,.0f}",
                             "last_seen": _dt})}</div>
<h2>Laden, no declared destination, within {UNDECLARED_RADIUS_KM:,} km of Ain Sokhna</h2>
<div class="scroll">{_table(undeclared, ["name", "dest_raw", "dest", "nav_status", "cargo_t", "draft_pct",
                                         "dist_km", "heading", "last_seen"],
                            {"cargo_t": lambda v: f"{v:,.0f}", "draft_pct": lambda v: f"{v:.0f}%",
                             "dist_km": lambda v: f"{v:,.0f}", "heading": lambda v: f"{v:.0f}",
                             "last_seen": _dt})}</div>
<h2>How to read this</h2>
<ul class="muted">
<li><b>Waiting</b> = laden cargo for Ain Sokhna that has not berthed: either inside the Ain Sokhna zone and not alongside an FSRU
 (wait counted from Bloomberg's ARRIVAL_TIME), or <b>short of the terminal</b> - off Port Said, in the canal or in the Gulf of Suez -
 after at least {WAIT_MIN_DAYS_DECLARED:.0f} days in {AOI_NAME}. For those the wait is counted from the day the ship entered the
 polygon, found by asking Bloomberg's polygon search about one past day at a time; ARRIVAL_TIME is no use there, as it only moves
 once the ship is cleared and starts its transit. A laden ship off Port Said that only declares "Port Said" counts after
 {WAIT_MIN_DAYS_UNDECLARED:.0f} days: usually an Ain Sokhna cargo not yet cleared, but that is an inference.
 The polygon count includes the last ~1 day of steaming in, so the wait is accurate to about a day.</li>
<li>Ships held north of Suez join the queue model with their real wait start, but cannot berth before ~{SUEZ_TRANSIT_DAYS:.0f} day of canal transit.</li>
<li><b>Queue model</b>: each active FSRU takes one cargo per <i>cycle</i> (its median gap between cargoes in the last 60 days, from TPD:DEX).
 That gap is set by regas send-out, not by berthing: ships are alongside for under 2 days. Queue = ships waiting + laden cargoes with a declared Egypt ETA.
 Cargoes still "FOR ORDERS" are invisible to it, so read the expected wait as a <b>lower bound</b>, especially beyond a week.</li>
<li>Bloomberg files the Egyptian FSRUs as FPSO, which is why they come from a separate query. Energos Eskimo / Power AIS can be weeks stale; their positions are fixed, but their draft is not current.</li>
<li>Damietta and Idku are treated as export terminals. Damietta FSRU's last cargo in TPD:DEX was July, so it is excluded from the queue until it receives again.</li>
<li>Bloomberg keeps only the current state. Each run is snapshotted, so realised waits can be measured from the history later.</li>
</ul>
</body></html>"""


# --- Snapshots -----------------------------------------------------------------------


def snapshot_dir() -> Path:
    return Path(os.getenv("EGYPT_LNG_SNAPSHOT_DIR", REPO_ROOT / "output" / "egypt_lng"))


# The day-by-day history (vessel, inbound, FSRU and summary logs, plus the
# growing discharge archive) lives in egypt_lng_history.


# --- Entry point -------------------------------------------------------------------


def run(out_path=None, snapshot=True, aoi_days=AOI_DAYS, verbose=True, email_to=None):
    """Pull, classify, forecast, record the day and write the report. ``email_to``
    mails it (summary in the body, the report attached); the CLI and the
    scheduled task default to ``EMAIL_TO``."""
    from Data.lng_report import egypt_lng_history as eh

    now = _now()
    base = snapshot_dir()
    area = pull_area_vessels(aoi_days)
    fsrus = pull_fsrus()
    fsrus["hours_since_seen"] = (now - fsrus["last_seen"]).dt.total_seconds() / 3600
    fleet = pull_fleet()
    hist = pull_discharge_history()
    if snapshot:
        # Fold today's TPD:DEX window into the local archive first, so berth
        # stats and charts use everything seen so far, not just ~4 months.
        hist = eh._typed_dis(eh._merge_discharges(eh.history_dir(base) / "discharges.csv",
                                                  hist, now.strftime("%Y-%m-%d")))

    laden = area.loc[area["cargo_status"].str.lower().eq("laden"), "imo"]
    presence = area_presence(laden)
    area_cls = classify_area(area, fsrus, now, hist, presence=presence)
    if snapshot:
        # A ship that waited off Port Said and then moved keeps its first start.
        area_cls = eh.carry_wait_start(base, area_cls, now)
    try:
        lu = el.load_latest()
    except Exception as e:  # a half-saved or re-formatted file must not stop the report
        print(f"Line-up not read: {e!r}")
        lu = el.empty_lineup()
    lineup = el.attach_bloomberg(lu, fleet, area_cls)
    area_cls = apply_lineup(area_cls, lineup, now)
    inbound = inbound_cargoes(fleet, area_cls, now)
    undeclared = undeclared_nearby(fleet, area_cls)
    stats = berth_stats(hist, now)
    queue, probes, berths = forecast_queue(area_cls, inbound, stats, now, lineup=lineup, lineup_fsrus=lu.fsrus)
    egypt_active = stats[stats["active"] & stats["berth"].isin(EGYPT_IMPORT_BERTHS)]
    best = egypt_active["cycle_days_best"].median() if len(egypt_active) else None
    _, probes_fast, _ = forecast_queue(area_cls, inbound, stats, now, cycle_override=best,
                                       lineup=lineup, lineup_fsrus=lu.fsrus)
    summary = build_summary(area_cls, fsrus, inbound, stats, queue, probes, probes_fast, now,
                            undeclared)
    facts = lineup_facts(lu, lineup, fsrus, now, area_cls)
    summary.update({k: v for k, v in facts.items() if k != "findings"})

    sokhna = ZONE_BY_NAME["Ain Sokhna"]
    figs = [
        plot_vessel_map(area_cls, fsrus, inbound),
        plot_vessel_map(area_cls, fsrus, inbound, center=(sokhna.lat, sokhna.lon), zoom=10.5,
                        title="Ain Sokhna close-up"),
        plot_berth_timeline(hist, queue, berths, now, lineup=lineup),
        plot_weekly_discharges(hist, now),
    ]
    story, history_figs, episodes, h = None, (), None, None
    if snapshot:
        level, verdict = delay_signal(summary)
        h = eh.record_day(base, now, {**summary, "level": level, "verdict": verdict},
                          area_cls, fsrus, inbound, hist,
                          raw_tables={"vessels": area_cls, "inbound": inbound, "fsrus": fsrus,
                                      "undeclared": undeclared, "queue": queue, "lineup": lineup},
                          lineup=lineup)
        story = eh.changes_since_previous(h)
        episodes = eh.waiting_episodes(h)
        history_figs = (eh.plot_queue_history(h), eh.plot_wait_history(h, episodes),
                        eh.plot_fsru_fill(h))
    html = build_html(summary, area_cls, fsrus, inbound, stats, queue, berths, figs, undeclared,
                      story=story, history_figs=history_figs, episodes=episodes,
                      n_days=len(h.dates) if h else 0, lineup_section=lineup_html(facts, lineup))
    out_path = Path(out_path or base / f"egypt_lng_delays_{now:%Y-%m-%d}.html")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    # A stable name to bookmark: always today's report.
    if out_path.parent == base:
        (base / "egypt_lng_delays_latest.html").write_text(html, encoding="utf-8")

    if verbose:
        level, verdict = delay_signal(summary)
        print(f"\nEgypt LNG delays - {summary['snapshot_utc']} UTC: {level.upper()} - {verdict}")
        if story:
            print("\n" + "\n  ".join(story))
        print("\nLine-up: " + (facts.get("lineup_file") or "none"))
        for f_ in facts["findings"]:
            print("  - " + f_.replace("<b>", "").replace("</b>", ""))
        for k, v in summary.items():
            print(f"  {k:38s} {v if not isinstance(v, float) else round(v, 2)}")
        cols = ["name", "state", "waiting_at", "zone", "nav_status", "cargo_status", "days_in_port",
                "days_in_area", "dest_raw"]
        print("\n" + area_cls.sort_values("state")[cols].to_string(index=False))
        if not queue.empty:
            print("\nQueue forecast:\n" + queue.to_string(index=False))
        print(f"\nReport: {out_path}")
    if email_to:
        try:
            send_report_email(summary, story, facts, out_path, email_to)
        except Exception as e:  # the report is on disk either way; say why the mail failed
            print(f"Email to {email_to} FAILED: {e!r}")
    return {"summary": summary, "area": area_cls, "fsrus": fsrus, "inbound": inbound,
            "berth_stats": stats, "queue": queue, "undeclared": undeclared, "history": hist, "figs": figs,
            "store": h, "story": story, "episodes": episodes, "html_path": out_path,
            "lineup": lineup, "lineup_facts": facts}


# --- Email -----------------------------------------------------------------------------

# Every run mails the report to Vasileios (asked for on 2026-11-25). Same address
# the desk's other reports use (report.py / daily_market_data_reporting.py).
EMAIL_TO = os.getenv("EGYPT_LNG_EMAIL_TO", "vasileios.giannoutsos@bgn-int.com")


def email_body(summary, story, facts) -> str:
    """Short inline-styled summary for the mail body. Outlook runs no JavaScript,
    so the interactive report (maps, charts, tables) travels as the attachment."""
    level, verdict = delay_signal(summary)
    s = summary
    td = "style='padding:4px 10px;border-bottom:1px solid #30363D;'"

    def wd(v):
        return "n/a" if pd.isna(v) else f"{v:.1f} d"

    rows = [
        ("Waiting to discharge", f"{s['waiting']} (longest {s['max_wait_so_far_days']:.1f} d"
                                 f"{', ' + s['longest_waiter'] if s.get('longest_waiter') else ''})"),
        ("Discharging now", f"{s['discharging']} · {s['active_fsrus']} active FSRUs"),
        ("Laden inbound, declared (≤7 d / ≤14 d)", f"{s['laden_inbound_7d']} / {s['laden_inbound_14d']}"),
        ("Line-up (alongside / allocated / unconfirmed)",
         f"{s.get('lineup_alongside', 0)} / {s.get('lineup_allocated', 0)} / {s.get('lineup_unconfirmed', 0)}"
         f" · report of {s.get('lineup_report_date') or 'n/a'}"),
        ("Model wait if arriving now / in 7 d", f"{wd(s['expected_wait_arrive_today'])} / {wd(s['expected_wait_arrive_7d'])}"
                                                 " (lower bound)"),
        ("FSRU fill (draft)", s.get("fsru_fill_pct") or "n/a"),
    ]
    table = "".join(f"<tr><td {td}><b>{k}</b></td><td {td}>{v}</td></tr>" for k, v in rows)
    finds = "".join(f"<li>{x}</li>" for x in facts.get("findings", []))
    changed = ""
    if story:
        head, *rest = story
        changed = f"<p><b>What changed</b> - {head}</p>" + (
            "<ul>" + "".join(f"<li>{x}</li>" for x in rest) + "</ul>" if rest else "")
    return f"""<html><body style="background:#0D1117;color:#C9D1D9;font-family:Arial,sans-serif;margin:10px;">
<h2 style="margin:4px 0;">Egypt LNG discharge delays &middot; {s['snapshot_utc']} UTC</h2>
<p style="border:1px solid {STATUS_HEX[level]};padding:6px 10px;display:inline-block;">
<b>{level.upper()}</b>: {verdict}</p>
<table cellpadding="0" cellspacing="0" style="border-collapse:collapse;font-size:13px;">{table}</table>
{('<p><b>Line-up vs AIS</b></p><ul>' + finds + '</ul>') if finds else ''}
{changed}
<p style="color:#8b949e;font-size:12px;">Full interactive report (map, berth timeline, queue, history) attached:
open the .html in a browser.</p>
</body></html>"""


def send_report_email(summary, story, facts, html_path, sending_to=EMAIL_TO):
    from Data.lng_report.emailer import send_email

    level, _ = delay_signal(summary)
    subject = (f"Egypt LNG delays {summary['snapshot_utc'][:10]}: {level.upper()} - "
               f"{summary['waiting']} waiting, longest {summary['max_wait_so_far_days']:.1f} d")
    send_email(email_body(summary, story, facts), subject, sending_to, attachment_path=html_path)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", help="HTML output path (default: <repo>/output/egypt_lng/)")
    p.add_argument("--aoi-days", type=int, default=AOI_DAYS, help="look-back for the polygon search")
    p.add_argument("--no-snapshot", action="store_true",
                   help="do not record today in the history (and leave the history sections out)")
    p.add_argument("--to", default=EMAIL_TO,
                   help=f"semicolon-separated Outlook recipients (default: {EMAIL_TO})")
    p.add_argument("--no-email", action="store_true", help="write the report but do not mail it")
    a = p.parse_args()
    run(out_path=a.out, snapshot=not a.no_snapshot, aoi_days=a.aoi_days,
        email_to=None if a.no_email else a.to)


if __name__ == "__main__":
    main()
