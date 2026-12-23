"""Vessel registry: one row per IMO with its specs, plus a log of changes.

Name, flag and owner changes are logged because they are how ships move in and
out of sanctioned trades (the "shadow fleet" re-flags and renames often).
"""

from __future__ import annotations

import pandas as pd

from OilTankerTracker import config as C

SPEC_COLS = [col for _, col in C.SPEC_FIELDS.values()] + ["false_flag", "flag_country"]
TRACKED = ["name", "flag", "beneficial_owner", "registered_owner", "charterer",
           "operational_status", "vessel_type_4"]


def update(registry: pd.DataFrame | None, snap: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Merge one snapshot into the registry. Returns (registry, new change rows)."""
    t = snap["snapshot_time"].iloc[0]
    new = snap[["imo"] + SPEC_COLS].set_index("imo")
    changes = []
    if registry is None or registry.empty:
        reg = new.copy()
        reg["first_seen"] = t
    else:
        reg = registry.set_index("imo")
        common = reg.index.intersection(new.index)
        for col in TRACKED:
            o = reg.loc[common, col].astype("string")
            n = new.loc[common, col].astype("string")
            changed = n.notna() & ~(o == n).fillna(False).astype(bool)
            for imo in changed[changed].index:
                a = o.at[imo]
                changes.append({"imo": imo, "snapshot_time": t, "field": col,
                                "old": None if pd.isna(a) else str(a), "new": str(n.at[imo])})
        added = new.index.difference(reg.index)
        # Latest values win; ships no longer in the roster keep their last row.
        first_seen = reg["first_seen"]
        reg = pd.concat([reg.drop(index=common, columns="first_seen"), new])
        reg["first_seen"] = first_seen.reindex(reg.index).fillna(t)
        reg.loc[added, "first_seen"] = t
    reg.loc[new.index, "last_in_roster"] = t
    reg = reg.reset_index().rename(columns={"index": "imo"})
    return reg, pd.DataFrame(changes, columns=["imo", "snapshot_time", "field", "old", "new"])


def load() -> pd.DataFrame | None:
    return pd.read_parquet(C.REGISTRY_FILE) if C.REGISTRY_FILE.exists() else None


def save(reg: pd.DataFrame, changes: pd.DataFrame) -> None:
    C.OUT_DIR.mkdir(parents=True, exist_ok=True)
    reg.to_parquet(C.REGISTRY_FILE, index=False)
    if len(changes):
        old = pd.read_parquet(C.REGISTRY_CHANGES_FILE) if C.REGISTRY_CHANGES_FILE.exists() else None
        allc = pd.concat([old, changes], ignore_index=True) if old is not None else changes
        allc.to_parquet(C.REGISTRY_CHANGES_FILE, index=False)
