"""Bloomberg port visits (BSRCH TPD:DEX saved searches), accumulated locally.

Each saved search returns at most 2,000 visits, newest first, with berth,
estimated quantity and, for imports, where the cargo was loaded
(``Origin_*``). That is authoritative load/discharge history, which the
snapshot inference can only approximate, but it needs a BIKEY per search
(config.TPD_BIKEYS), made in the Terminal.

Pulled daily and appended; a pull whose oldest row is newer than the newest
row already stored has a gap, which is logged.
"""

from __future__ import annotations

import logging

import pandas as pd

from OilTankerTracker import bbg
from OilTankerTracker import config as C

log = logging.getLogger(__name__)

KEY_COLS = ["search", "Imo", "Berth_Name", "Visit_Type", "Arrival"]
DATE_COLS = ["Arrival", "Departure", "Origin_Departuredate", "Destination_Arrivaldate"]
NUM_COLS = ["Estimated_Qty", "Qtymtonnes", "Qtymcm", "Duration_Ofstay", "Imo"]


def normalise(raw: pd.DataFrame, search: str, pulled_at: pd.Timestamp) -> pd.DataFrame:
    df = raw.copy()
    for c in DATE_COLS:
        if c in df:
            df[c] = pd.to_datetime(df[c].replace("", None), errors="coerce")
    for c in NUM_COLS:
        if c in df:
            df[c] = pd.to_numeric(df[c].replace("", None), errors="coerce")
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].astype("string")
    df.insert(0, "search", search)
    df["pulled_at"] = pulled_at
    return df


def pull_all(bikeys: dict[str, str] | None = None) -> dict:
    """Pull every configured search and append to the store. Returns a summary."""
    bikeys = {k: v for k, v in (bikeys or C.TPD_BIKEYS).items() if v}
    if not bikeys:
        return {"skipped": "no TPD:DEX BIKEYs configured"}
    now = pd.Timestamp.now(tz="UTC")
    stored = pd.read_parquet(C.TPD_FILE) if C.TPD_FILE.exists() else pd.DataFrame()
    summary, frames = {}, []
    for name, key in bikeys.items():
        raw = bbg.pull_tpd(key)
        if raw.empty:
            log.warning("TPD search %s (%s) came back empty", name, key)
            summary[name] = 0
            continue
        df = normalise(raw, name, now)
        if len(df) >= 2000:
            log.info("TPD %s hit the 2,000-row cap; oldest row %s", name, df["Arrival"].min())
        if len(stored) and (stored["search"] == name).any():
            newest = stored.loc[stored["search"] == name, "Arrival"].max()
            if pd.notna(newest) and df["Arrival"].min() > newest:
                log.warning("TPD %s: gap between stored (to %s) and this pull (from %s)",
                            name, newest, df["Arrival"].min())
        frames.append(df)
        summary[name] = len(df)
    if frames:
        allv = pd.concat([stored, *frames], ignore_index=True) if len(stored) else pd.concat(frames)
        # Later pulls win: a visit's departure and quantity fill in once it ends.
        allv = allv.sort_values("pulled_at").drop_duplicates(KEY_COLS, keep="last")
        C.OUT_DIR.mkdir(parents=True, exist_ok=True)
        allv.to_parquet(C.TPD_FILE, index=False)
        summary["stored_total"] = len(allv)
    return summary
