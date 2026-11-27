"""SMARD (Bundesnetzagentur) hourly data for the morning brief's Power Mix section (D-080): DE-LU and FR day-ahead
prices and German generation by fuel. Public data; ids and endpoint in ``configs/sources/smard.yaml``.

Side table ``data/live/side/smard_hourly.parquet``, long: (series, utc_start, value, ingestion_time). ``fetch`` takes
the HTTP getter as an argument so the parsing is testable offline.
"""
from __future__ import annotations

import concurrent.futures as cf
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from ttf_forecaster.settings import load_config

SIDE_FILE = "smard_hourly.parquet"
COLUMNS = ["series", "utc_start", "value", "ingestion_time"]


def source_config(config_dir: str | None = None) -> dict[str, Any]:
    src = load_config("sources/smard", config_dir)
    if src.get("status") != "known":
        raise RuntimeError(f"configs/sources/smard.yaml: status {src.get('status')!r}, not known")
    return src


def http_get_json(url: str) -> dict | None:
    import requests  # noqa: PLC0415 - only on a live pull

    for _ in range(3):
        try:
            r = requests.get(url, timeout=30)
            if r.status_code == 200:
                return r.json()
            if r.status_code == 404:
                return None
        except requests.RequestException:
            pass
    raise RuntimeError(f"SMARD request failed: {url}")


def parse_chunk(payload: dict | None) -> pd.Series:
    """One SMARD chunk -> Series (UTC interval start -> value), nulls dropped."""
    rows = [v for v in (payload or {}).get("series", []) if v[1] is not None]
    if not rows:
        return pd.Series(dtype="float64", index=pd.DatetimeIndex([], tz="UTC"))
    return pd.Series([v for _, v in rows], index=pd.to_datetime([t for t, _ in rows], unit="ms", utc=True), dtype="float64")


def fetch(get: Callable[[str], dict | None], src: dict[str, Any], start: pd.Timestamp, workers: int = 8) -> pd.DataFrame:
    """Every configured series from ``start`` (UTC) to SMARD's latest chunk, long format."""
    base, region, res = src["base_url"], src["region"], src["resolution"]
    t0 = pd.Timestamp(start).value // 10**6 - 7 * 86_400_000  # chunks are weekly
    jobs = []
    for fid in src["series"]:
        idx = (get(f"{base}/{fid}/{region}/index_{res}.json") or {}).get("timestamps", [])
        jobs += [(int(fid), f"{base}/{fid}/{region}/{fid}_{region}_{res}_{t}.json") for t in idx if t >= t0]
    with cf.ThreadPoolExecutor(workers) as ex:
        parts = list(ex.map(lambda j: (j[0], parse_chunk(get(j[1]))), jobs))
    frames = []
    for fid, s in parts:
        s = s.loc[s.index >= pd.Timestamp(start)]
        if len(s):
            frames.append(pd.DataFrame({"series": src["series"][fid]["name"], "utc_start": s.index, "value": s.values}))
    if not frames:
        return pd.DataFrame(columns=COLUMNS)
    d = pd.concat(frames, ignore_index=True).drop_duplicates(["series", "utc_start"], keep="last")
    return d.assign(ingestion_time=pd.Timestamp.now(tz="UTC"))[COLUMNS]


def merge_overwrite(stored: pd.DataFrame, new: pd.DataFrame, keep_days: int) -> pd.DataFrame:
    """New values replace stored ones for the same (series, hour): SMARD revises actuals."""
    d = pd.concat([stored, new], ignore_index=True) if stored is not None and len(stored) else new
    d = d.sort_values("ingestion_time").drop_duplicates(["series", "utc_start"], keep="last")
    cut = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=keep_days)
    return d.loc[d["utc_start"] >= cut].sort_values(["series", "utc_start"]).reset_index(drop=True)


def pull(root: Path, get: Callable[[str], dict | None] = http_get_json, src: dict[str, Any] | None = None) -> dict[str, Any]:
    src = src or source_config()
    path = Path(root) / "side" / SIDE_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    stored = pd.read_parquet(path) if path.exists() else pd.DataFrame(columns=COLUMNS)
    start = pd.Timestamp.now(tz="UTC").normalize() - pd.Timedelta(days=int(src["pull_days"]))
    new = fetch(get, src, start)
    out = merge_overwrite(stored, new, int(src["keep_days"]))
    out.to_parquet(path, index=False)
    last = new.groupby("series")["utc_start"].max() if len(new) else pd.Series(dtype=object)
    return {"rows": len(new), "series": int(new["series"].nunique()) if len(new) else 0,
            "last_price_de": str(last.get("price_de")), "last_gen_solar": str(last.get("gen_solar"))}


def load(root: Path, as_of: pd.Timestamp | None = None) -> pd.DataFrame:
    """Wide hourly frame (UTC index, one column per series) of the rows ingested by ``as_of``."""
    path = Path(root) / "side" / SIDE_FILE
    if not path.exists():
        return pd.DataFrame()
    d = pd.read_parquet(path)
    if as_of is not None and len(d):
        d = d.loc[d["ingestion_time"] <= pd.Timestamp(as_of)]
    if d.empty:
        return pd.DataFrame()
    return d.pivot_table(index="utc_start", columns="series", values="value", aggfunc="last").sort_index()
