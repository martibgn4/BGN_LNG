"""Inputs of the LNG morning brief: everything visible in the live store at the as-of time, as tidy wide frames.

Read-only. Curves and observations go through the point-in-time resolvers (latest visible vintage at ``as_of``);
forecasts keep every visible run so day-over-day revisions can be measured. Grades A-C are all admitted: the brief
is situational awareness, not a backtest (no result here is evidence of skill).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from ttf_forecaster.data import jkm_moc, power_forwards, smard
from ttf_forecaster.data.storage import ParquetStore
from ttf_forecaster.features.point_in_time import resolve_as_of, resolve_curves_as_of
from ttf_forecaster.settings import PROJECT_ROOT, load_config

LOCAL_TZ = "Europe/Amsterdam"

OBS_PREFIXES = ("price.", "storage.", "flow.", "lng.", "freight.", "fx.", "vol.", "prod.", "gas.", "demand.", "rates.", "infl.", "cot.", "opt.",
                "weather.", "power.de.", "power.fr.")
FC_PREFIXES = ("weather.", "efor.", "outage.no.", "lng.arrivals.", "power.de.outage_", "power.fr.outage_")


@dataclass
class BriefData:
    as_of: pd.Timestamp
    curves: dict[str, pd.DataFrame]          # hub -> (local trade date x delivery month) settles
    units: dict[str, str]                    # hub -> price unit
    obs: pd.DataFrame                        # (local date x series_id) latest visible value
    forecasts: pd.DataFrame                  # every visible run of the forecast series (long)
    contracts: pd.DataFrame                  # vendor last-trade dates
    oi: pd.DataFrame = field(default_factory=pd.DataFrame)   # TTF open interest (date x month)
    volume: pd.DataFrame = field(default_factory=pd.DataFrame)
    last_points: dict[str, pd.Timestamp] = field(default_factory=dict)  # series/hub -> last local date
    fleet: pd.DataFrame = field(default_factory=pd.DataFrame)  # LNG vessel snapshots (COMDTY:SHIP), visible ones
    moc: pd.DataFrame = field(default_factory=pd.DataFrame)    # Platts JKM MOC trades (data/jkm_moc.py), visible ones
    power_fwd: pd.DataFrame = field(default_factory=pd.DataFrame)  # EEX DE/FR power settles (data/power_forwards.py)
    smard: pd.DataFrame = field(default_factory=pd.DataFrame)      # SMARD hourly, wide, UTC index (data/smard.py)


def brief_config(config_dir: str | None = None) -> dict[str, Any]:
    return load_config("brief", config_dir)


def store_root(config_dir: str | None = None) -> Path:
    return PROJECT_ROOT / load_config("pipeline", config_dir)["real"]["store"]


def _local_date(ts: pd.Series) -> pd.Series:
    return ts.dt.tz_convert(LOCAL_TZ).dt.tz_localize(None).dt.normalize()


def _wide_curve(df: pd.DataFrame) -> pd.DataFrame:
    d = df.assign(date=_local_date(df["trade_date"]),
                  month=df["delivery_start"].dt.tz_convert(LOCAL_TZ).dt.tz_localize(None).dt.to_period("M")
                  .dt.to_timestamp())
    return d.pivot_table(index="date", columns="month", values="value", aggfunc="last").sort_index()


def _series_ids(root: Path, kind: str, prefixes: tuple[str, ...]) -> list[str]:
    kdir = root / "normalised" / kind
    return sorted(p.name.split("=", 1)[1] for p in kdir.glob("series_id=*") if p.name.split("=", 1)[1].startswith(prefixes))


def load(as_of: pd.Timestamp | str | None = None, *, config_dir: str | None = None,
         root: Path | None = None) -> BriefData:
    """Load the brief inputs visible at ``as_of`` (default: now)."""
    cfg = brief_config(config_dir)
    root = root or store_root(config_dir)
    as_of = pd.Timestamp(as_of or pd.Timestamp.now(tz="UTC"))
    as_of = as_of.tz_localize("UTC") if as_of.tzinfo is None else as_of.tz_convert("UTC")
    start = as_of - pd.DateOffset(years=int(cfg["history_years"]))
    store = ParquetStore(root)

    cur = store.read_normalised("curve", start=start)
    cur = cur.loc[cur["tenor_type"] == "M"]  # monthly contracts only (strips are built from months)
    cur = resolve_curves_as_of(cur, as_of, allowed_grades=None)
    curves, units = {}, {}
    for hub, g in cur.loc[cur["field"] == "settle"].groupby("hub"):
        curves[str(hub)] = _wide_curve(g)
        units[str(hub)] = str(g["unit"].iloc[-1])
    ttf = cur.loc[cur["hub"] == "TTF"]
    oi = _wide_curve(ttf.loc[ttf["field"] == "open_interest"]) if (ttf["field"] == "open_interest").any() else pd.DataFrame()
    vol = _wide_curve(ttf.loc[ttf["field"] == "volume"]) if (ttf["field"] == "volume").any() else pd.DataFrame()

    ids = _series_ids(root, "observation", OBS_PREFIXES)
    ids = [i for i in ids if not (i.startswith("weather.") and "_obs_" not in i and "normals" not in i)]
    obs = store.read_normalised("observation", series_ids=ids, start=start)
    obs = resolve_as_of(obs, as_of, allowed_grades=None)
    obs = obs.loc[obs["event_time"] <= as_of + pd.Timedelta(days=400)]  # normals/schedules may sit ahead
    # Weather normals are climatology of PAST years, so future-dated normal days are known today; the store stamps
    # publication_time = event day, which would hide them under the as-of rule. Read their latest revision directly.
    nids = [i for i in ids if "normals" in i]
    if nids:
        nrm = store.read_normalised("observation", series_ids=nids)
        nrm = nrm.sort_values(["series_id", "event_time", "revision"]).drop_duplicates(["series_id", "event_time"], keep="last")
        obs = pd.concat([obs.loc[~obs["series_id"].isin(nids)], nrm], ignore_index=True)
    obs = obs.assign(date=_local_date(obs["event_time"]))
    wide = obs.pivot_table(index="date", columns="series_id", values="value", aggfunc="last").sort_index()

    fids = _series_ids(root, "forecast", FC_PREFIXES)
    keep_w = {f"weather.{g}.hdd18_degc_day" for g in [cfg["weather"]["region"], *cfg["weather"]["countries"]]}
    fids = [i for i in fids if not i.startswith("weather.") or i in keep_w]
    keep_o = {f"power.{c}.outage_{x}_unavail_mw" for c, fuels in ((cfg.get("power_mix") or {}).get("outages") or {}).items()
              for cols in fuels.values() for x in cols}
    fids = [i for i in fids if not i.startswith(("power.de.outage_", "power.fr.outage_")) or i in keep_o]
    fc = store.read_normalised("forecast", series_ids=fids, start=as_of - pd.Timedelta(days=45))
    fc = fc.loc[fc["publication_time"] <= as_of]

    contracts = store.read_normalised("contract_metadata")
    fleet_path = root / "side" / "lng_vessel_snapshots.parquet"
    fleet = pd.read_parquet(fleet_path) if fleet_path.exists() else pd.DataFrame()
    if len(fleet):
        fleet = fleet.loc[fleet["publication_time"] <= as_of]

    moc = jkm_moc.load(root)
    if len(moc):  # update_time is naive UTC
        moc = moc.loc[moc["update_time"] <= as_of.tz_localize(None)].reset_index(drop=True)

    pfwd = power_forwards.load(root, as_of)
    sm = smard.load(root, as_of)

    last = {f"curve:{h}": w.index.max() for h, w in curves.items()}
    if len(moc):
        last["jkm_moc"] = moc["update_time"].max().normalize()
    if len(pfwd):
        last["power_fwd"] = pd.Timestamp(pfwd["trade_date"].max())
    if len(sm) and "price_de" in sm:
        p = sm["price_de"].dropna()
        if len(p):
            last["smard"] = p.index.max().tz_convert(LOCAL_TZ).tz_localize(None).normalize()
    for sid in wide.columns:
        s = wide[sid].dropna()
        s = s.loc[s.index <= as_of.tz_convert(LOCAL_TZ).tz_localize(None)]
        if len(s):
            last[sid] = s.index.max()
    if len(fleet):
        last["fleet"] = fleet["snapshot_time"].max().tz_convert(LOCAL_TZ).tz_localize(None)
    liq_path = root / "side" / "liquefaction_trains.parquet"
    if liq_path.exists():
        lm = pd.read_parquet(liq_path, columns=["modifiedDate"])["modifiedDate"].max()
        if pd.notna(lm):
            last["liquefaction"] = pd.Timestamp(lm).tz_localize(None) if pd.Timestamp(lm).tzinfo else pd.Timestamp(lm)
    for sid, g in fc.groupby("series_id"):
        last[f"forecast:{sid}"] = g["issue_time"].max().tz_convert(LOCAL_TZ).tz_localize(None)
    return BriefData(as_of=as_of, curves=curves, units=units, obs=wide, forecasts=fc, contracts=contracts,
                     oi=oi, volume=vol, last_points=last, fleet=fleet, moc=moc, power_fwd=pfwd, smard=sm)
