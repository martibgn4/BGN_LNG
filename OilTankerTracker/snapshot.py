"""Daily fleet snapshot: pull, tidy, store, load.

A snapshot is the state of every tracked tanker at one request time. Bloomberg
gives no history for this domain, so the stored snapshots *are* the history:
port calls, voyages and routes are all rebuilt from them (see ``voyages``).
"""

from __future__ import annotations

import datetime as dt
import logging

import numpy as np
import pandas as pd

from OilTankerTracker import bbg
from OilTankerTracker import config as C

log = logging.getLogger(__name__)

LABEL_TO_COL = {label: col for label, col in C.ALL_FIELDS.values()}


def _blank_to_na(v):
    if isinstance(v, str):
        v = v.strip()
        return v if v else None
    return v


def _to_utc(series: pd.Series) -> pd.Series:
    """blpapi datetimes (with blpapi FixedOffset tz), '' and None -> UTC Timestamps."""
    def conv(v):
        v = _blank_to_na(v)
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return pd.NaT
        # AIS placeholders (year 1 / 9999 ETAs) overflow pandas' ns range.
        if isinstance(v, (dt.datetime, dt.date)) and not 1970 <= v.year <= 2100:
            return pd.NaT
        if isinstance(v, dt.datetime) and v.tzinfo is not None:
            off = v.utcoffset() or dt.timedelta(0)
            return pd.Timestamp(v.replace(tzinfo=None) - off, tz="UTC")
        try:
            ts = pd.Timestamp(v)
        except (ValueError, TypeError):
            return pd.NaT
        return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
    return pd.to_datetime(series.map(conv), utc=True)


def split_port(text) -> tuple[str | None, str | None, str | None]:
    """'Suez Canal, Egypt, Middle East & North Africa' -> (port, country, region).

    Country is everything between the first and last parts, because some
    country names carry a comma ('Djeno, Congo, Republic, Sub-Saharan Africa').
    """
    text = _blank_to_na(text)
    if not isinstance(text, str):
        return None, None, None
    parts = [p.strip() for p in text.split(",")]
    if len(parts) == 1:
        return parts[0], None, None
    if len(parts) == 2:
        return parts[0], parts[1], None
    return parts[0], ", ".join(parts[1:-1]), parts[-1]


def split_country_region(text) -> tuple[str | None, str | None]:
    """'United States of America, North America' -> (country, region)."""
    text = _blank_to_na(text)
    if not isinstance(text, str):
        return None, None
    parts = [p.strip() for p in text.split(",")]
    if len(parts) == 1:
        return parts[0], None
    return ", ".join(parts[:-1]), parts[-1]


def normalise(raw: pd.DataFrame, snapshot_time: pd.Timestamp) -> pd.DataFrame:
    """Bloomberg labels -> snake_case columns with proper types and derived flags."""
    missing = [lbl for lbl in LABEL_TO_COL if lbl not in raw.columns]
    if missing:
        raise ValueError(f"snapshot lacks Bloomberg columns {missing}")
    df = raw[list(LABEL_TO_COL)].rename(columns=LABEL_TO_COL).copy()
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].map(_blank_to_na)

    df["imo"] = pd.to_numeric(df["imo"], errors="coerce")
    df = df.dropna(subset=["imo"]).drop_duplicates("imo")
    df["imo"] = df["imo"].astype("int64")
    for c in C.NUMERIC_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
    for c in C.DATETIME_COLS:
        df[c] = _to_utc(df[c])
    for c in C.DATE_COLS:
        df[c] = pd.to_datetime(df[c].map(lambda v: v if v is not None else pd.NaT), errors="coerce")
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].astype("string")

    snap = pd.Timestamp(snapshot_time)
    snap = snap.tz_localize("UTC") if snap.tzinfo is None else snap.tz_convert("UTC")
    df.insert(0, "snapshot_time", snap)

    for side in ("depart", "arrival"):
        parts = df[f"{side}_port"].map(split_port)
        df[f"{side}_port_name"] = parts.str[0].astype("string")
        df[f"{side}_country"] = parts.str[1].astype("string")
        df[f"{side}_region"] = parts.str[2].astype("string")
    cr = df["dest_country_region"].map(split_country_region)
    df["dest_country"] = cr.str[0].astype("string")
    df["dest_region"] = cr.str[1].astype("string")

    # Bloomberg marks a flag it believes is fraudulent as "<Country> False".
    flag = df["flag"].fillna("")
    df["false_flag"] = flag.str.endswith(" False")
    df["flag_country"] = flag.str.replace(r" False$", "", regex=True).replace("", pd.NA).astype("string")

    status = df["cargo_status"].str.lower()
    df["laden"] = status.eq("laden").fillna(False).astype(bool)
    df["cargo_status"] = status.astype("string")
    df["in_port"] = (df["arrival_time"].notna()
                     & (df["depart_time"].isna() | (df["arrival_time"] > df["depart_time"]))).astype(bool)
    df["days_since_seen"] = (snap - df["last_seen"]).dt.total_seconds() / 86400
    df["stale"] = (df["days_since_seen"].isna() | (df["days_since_seen"] > C.STALE_DAYS)).astype(bool)
    return df.reset_index(drop=True)


def take(vessel_types=C.VESSEL_TYPES) -> tuple[pd.DataFrame, dict]:
    """Pull and tidy one snapshot of the whole fleet. Returns (snapshot, summary)."""
    t0 = pd.Timestamp.now(tz="UTC")
    roster = bbg.pull_roster(vessel_types)
    raw = bbg.pull_details(roster["IMO"])
    if raw.empty:
        raise RuntimeError("Detail BSRCH came back empty for every batch. A field in "
                           "config.ALL_FIELDS may no longer be recognised: run "
                           "bbg.check_fields() to find it.")
    snap = normalise(raw, t0)
    # The IMO filter ignores type, so keep only roster ships (and say what was lost).
    snap = snap[snap["imo"].isin(roster["IMO"])].reset_index(drop=True)
    lost = sorted(set(roster["IMO"]) - set(snap["imo"]))
    summary = {
        "snapshot_time": t0, "roster": len(roster), "rows": len(snap), "missing_imos": len(lost),
        "seconds": (pd.Timestamp.now(tz="UTC") - t0).total_seconds(),
    }
    if lost:
        log.warning("%d roster ships missing from the detail pull, e.g. %s", len(lost), lost[:10])
    return snap, summary


def path_for(snapshot_time: pd.Timestamp):
    return C.SNAPSHOT_DIR / f"{snapshot_time:%Y-%m-%d_%H%M}.parquet"


def save(snap: pd.DataFrame):
    C.SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
    p = path_for(snap["snapshot_time"].iloc[0])
    snap.to_parquet(p, index=False, compression="zstd")
    return p


def list_snapshots() -> list:
    return sorted(C.SNAPSHOT_DIR.glob("*.parquet")) if C.SNAPSHOT_DIR.exists() else []


def last_snapshot_time() -> pd.Timestamp | None:
    files = list_snapshots()
    if not files:
        return None
    return pd.read_parquet(files[-1], columns=["snapshot_time"])["snapshot_time"].iloc[0]


def load_all(columns=None) -> pd.DataFrame:
    files = list_snapshots()
    if not files:
        return pd.DataFrame()
    return pd.concat([pd.read_parquet(f, columns=columns) for f in files], ignore_index=True)
