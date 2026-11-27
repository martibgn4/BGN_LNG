"""S&P Global (Platts) Global LNG Analytics: liquefaction trains, for the morning brief's capacity section (user request
2026-10-26). Licensed data; snapshots live only in the git-ignored store (``data/live/side/liquefaction_trains.parquet``).

Two ways in, same output (one row per train):
* ``from_api()``: ``spgci.LNGGlobalAnalytics().get_assets_contracts_liquefaction_trains`` (the "Liquefaction-Trains" table the
  Excel add-in reads) joined to ``get_assets_contracts_liquefaction_projects`` for market/basin. Credentials come ONLY from
  the environment (``SPGCI_USERNAME``, ``SPGCI_PASSWORD``, optional ``SPGCI_APPKEY``); nothing is read from source files.
* ``from_workbook(path)``: the cached results of the user's Platts add-in workbook (sheet ``LiquefactionTrains``, header row
  28), i.e. the same table as of the workbook's last refresh.

The trains table is long (one row per train x feature: capacity, capex, storage, heat content); ``tidy`` pivots it to one
row per train with ``capacity_mtpa``.
"""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

SIDE_FILE = "liquefaction_trains.parquet"
DATE_COLS = ["announcedStartDate", "estimatedStartDate", "estimatedFirstCargoDate", "latestAnnouncedFinalInvestmentDecisionDate",
             "offlineDate", "announcedStartDateAtFinalInvestmentDecision", "modifiedDate", "statusModifiedDate",
             "estimatedStartDateModifiedDate"]
KEEP = ["liquefactionTrainId", "liquefactionProjectId", "liquefactionProject", "liquefactionTrain", "supplyMarket",
        "supplyBasin", "trainStatus", "greenBrownfield", "projectType", "liquefactionTechnology", "riskFactorOverall",
        *DATE_COLS]


class CredentialsMissing(RuntimeError):
    pass


def tidy(long: pd.DataFrame) -> pd.DataFrame:
    """One row per train: attributes + ``capacity_mtpa`` (feature 'capacity', uom mmtpa) + ``capex_usd_m``."""
    df = long.copy()
    df.columns = [str(c) for c in df.columns]
    feat = df.pivot_table(index="liquefactionTrainId", columns="liquefactionTrainFeature",
                          values="liquefactionTrainFeatureValue", aggfunc="first") if "liquefactionTrainFeature" in df else None
    attrs = df[[c for c in KEEP if c in df.columns]].drop_duplicates("liquefactionTrainId").set_index("liquefactionTrainId")
    for c in DATE_COLS:
        if c in attrs:
            attrs[c] = pd.to_datetime(attrs[c], errors="coerce", utc=True).dt.tz_localize(None)
    if feat is not None:
        attrs["capacity_mtpa"] = pd.to_numeric(feat.get("capacity"), errors="coerce").reindex(attrs.index)
        attrs["capex_usd_m"] = pd.to_numeric(feat.get("capex"), errors="coerce").reindex(attrs.index)
    attrs["riskFactorOverall"] = pd.to_numeric(attrs.get("riskFactorOverall"), errors="coerce")
    return attrs.reset_index()


def from_workbook(path: str | Path, sheet: str = "LiquefactionTrains", header_row: int = 28) -> pd.DataFrame:
    """Cached add-in results (values only; no formula is evaluated, no macro runs)."""
    import openpyxl  # noqa: PLC0415

    wb = openpyxl.load_workbook(path, data_only=True, read_only=True)
    rows = list(wb[sheet].iter_rows(values_only=True))
    hdr = rows[header_row - 1]
    keep = [i for i, h in enumerate(hdr) if h is not None]
    data = [[r[i] for i in keep] for r in rows[header_row:] if any(r[i] not in (None, "") for i in keep)]
    long = pd.DataFrame(data, columns=[hdr[i] for i in keep]).replace({"": None})
    if "liquefactionTrainId" not in long or "liquefactionTrainFeature" not in long:
        raise ValueError(f"{path}: sheet {sheet!r} row {header_row} is not the Liquefaction-Trains header")
    return tidy(long)


def from_api(user: str | None = None, pw: str | None = None, appkey: str | None = None) -> pd.DataFrame:
    """Live pull through spgci. Credentials: the arguments if given (see ``desk_credentials``), else the environment."""
    user, pw = user or os.environ.get("SPGCI_USERNAME"), pw or os.environ.get("SPGCI_PASSWORD")
    appkey = appkey if appkey is not None else os.environ.get("SPGCI_APPKEY", "")
    if not user or not pw:
        raise CredentialsMissing("Set SPGCI_USERNAME and SPGCI_PASSWORD (and SPGCI_APPKEY if your account needs one) in "
                                 "your environment to pull from the S&P Global API.")
    import spgci as ci  # noqa: PLC0415

    ci.set_credentials(user, pw, appkey)
    lng = ci.LNGGlobalAnalytics()
    trains = lng.get_assets_contracts_liquefaction_trains(paginate=True)
    if "supplyMarket" not in trains.columns or trains["supplyMarket"].isna().all():
        proj = lng.get_assets_contracts_liquefaction_projects(paginate=True)
        cols = [c for c in ("liquefactionProjectId", "supplyMarket", "supplyBasin") if c in proj.columns]
        trains = trains.drop(columns=[c for c in cols[1:] if c in trains.columns]).merge(
            proj[cols].drop_duplicates("liquefactionProjectId"), on="liquefactionProjectId", how="left")
    return tidy(trains)


def desk_credentials(repo_root: Path) -> tuple[str, str]:
    """The S&P credentials the desk report uses (``Data/lng_report/platts.py``: SPGCI_USERNAME / SPGCI_PASSWORD, which read
    the environment first). Used only when the user passes ``--desk-credentials``; never logged or copied."""
    import importlib.util  # noqa: PLC0415

    path = Path(repo_root) / "Data" / "lng_report" / "platts.py"
    spec = importlib.util.spec_from_file_location("_desk_platts", path)
    if spec is None or spec.loader is None:
        raise CredentialsMissing(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    user, pw = getattr(mod, "SPGCI_USERNAME", None), getattr(mod, "SPGCI_PASSWORD", None)
    if not user or not pw:
        raise CredentialsMissing(f"{path} defines no SPGCI_USERNAME / SPGCI_PASSWORD")
    return str(user), str(pw)


def save_snapshot(df: pd.DataFrame, root: Path, source: str) -> Path:
    """Append a snapshot (vintages kept: start dates and statuses slip over time)."""
    path = Path(root) / "side" / SIDE_FILE
    snap = df.assign(snapshot_time=pd.Timestamp.now(tz="UTC"), source=source,
                     data_modified_max=df["modifiedDate"].max() if "modifiedDate" in df else pd.NaT)
    if path.exists():
        snap = pd.concat([pd.read_parquet(path), snap], ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    snap.to_parquet(path, index=False)
    return path


def load_latest(root: Path) -> pd.DataFrame:
    path = Path(root) / "side" / SIDE_FILE
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_parquet(path)
    last = df["snapshot_time"].max()
    out = df.loc[df["snapshot_time"] == last].reset_index(drop=True)
    out.attrs["snapshot_time"] = last
    out.attrs["source"] = str(out["source"].iloc[0]) if len(out) else ""
    return out
