"""Daily log of tracker-derived market features, for the freight and differential models.

Bloomberg has no history of ship positions, so supply-side features (ballasters heading to
each load region, crude on the water, long-laden ships) only exist from the day the tracker
started. This module writes one long-format row per feature per snapshot day to
``FEATURES_FILE`` so that, after six to twelve months, they can be tested in
``OilRouteModel`` against the same walk-forward bench as the price features.

Re-running for a day replaces that day's rows; nothing else is touched.
"""

from __future__ import annotations

import pandas as pd

from OilTankerTracker import config as C

FEATURES_FILE = C.OUT_DIR / "daily_features.parquet"
CLASSES = ("VLCC", "Suezmax", "Aframax")


def daily_features(snap: pd.DataFrame, voy: pd.DataFrame, fix: pd.DataFrame | None) -> pd.DataFrame:
    """Long frame: date, feature, value. Counts are ships, volumes mb or Mt as named."""
    from OilTankerTracker import fixtures as F
    from OilTankerTracker import grades as G

    t = snap["snapshot_time"].iloc[0].tz_convert(None)
    day = t.normalize()
    rows: list[tuple[str, float]] = []
    s = F.ship_state(snap)
    s["dwt"] = snap["dwt"].to_numpy()
    s["size_class"] = F.size_class(s["dwt"])
    crude = s[(s["vessel_type_4"] == "Crude Oil Tanker") & ~s["stale"].fillna(False).astype(bool)
              & (s["dwt"] >= 55_000)]
    laden = crude["laden"].fillna(False).astype(bool)
    for cls in CLASSES:
        c = crude[crude["size_class"] == cls]
        lc = c["laden"].fillna(False).astype(bool)
        rows.append((f"fleet.{cls}.laden_share", float(lc.mean()) if len(c) else float("nan")))
        # ballast ships by region they are heading to (or sitting in): the supply side
        for reg, n in c[~lc].groupby("region_ahead").size().items():
            rows.append((f"ballast_ahead.{cls}.{reg}", float(n)))
    rows.append(("fleet.crude.laden_share", float(laden.mean()) if len(crude) else float("nan")))

    lcr = G.laden_crude(snap, voy, fix)
    rows.append(("on_water.crude_mb", float(lcr["mb"].sum())))
    for reg, v in lcr.groupby("dest_region")["mb"].sum().items():
        rows.append((f"on_water.crude_mb.to.{reg}", float(v)))

    from OilTankerTracker.report import long_laden
    ll = long_laden(snap, voy)
    llc = ll[ll["cargo_product"] == "Crude/Condensates"]
    rows.append(("long_laden.crude.ships", float(len(llc))))
    rows.append(("long_laden.crude_mb", float(llc["cargo_kt"].sum() * C.BBL_PER_T["Crude/Condensates"] / 1e3)))

    if fix is not None and len(fix):
        tb = F.tonnage_balance(fix, snap)
        for r in tb.itertuples():
            rows.append((f"tonnage.{r.size_class}.{r.origin}.fixtures_next", float(r.fixtures_next)))
            rows.append((f"tonnage.{r.size_class}.{r.origin}.unfixed_ballasters", float(r.unfixed_ballasters)))
        last7 = fix[(fix["fixture_date"] > day - pd.Timedelta(days=7)) & (fix["fixture_date"] <= day)]
        for (reg, cls), n in last7.groupby(["origin", "size_class"]).size().items():
            rows.append((f"fixtures_7d.{cls}.{reg}", float(n)))
        rows.append(("fixtures_7d.total", float(len(last7))))

    out = pd.DataFrame(rows, columns=["feature", "value"])
    out.insert(0, "date", day)
    out["snapshot_time"] = t
    return out


def append(rows: pd.DataFrame) -> int:
    """Replace this day's rows in the store. Returns the store's row count."""
    if FEATURES_FILE.exists():
        old = pd.read_parquet(FEATURES_FILE)
        old = old[~old["date"].isin(rows["date"].unique())]
        rows = pd.concat([old, rows], ignore_index=True)
    rows.sort_values(["date", "feature"]).to_parquet(FEATURES_FILE, index=False)
    return len(rows)


def load_wide() -> pd.DataFrame:
    """date x feature."""
    if not FEATURES_FILE.exists():
        return pd.DataFrame()
    return pd.read_parquet(FEATURES_FILE).pivot_table(index="date", columns="feature", values="value")
