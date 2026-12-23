"""Vintaged market-data cache: ``data_cache/<asof>/<name>.parquet`` + ``manifest.json``.

A VaR run reads only from here, so any past run can be reproduced on exactly
the data it used. ``refresh`` writes a new vintage; nothing is overwritten in
place except a re-pull for the same as-of date, which replaces it whole.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


class CacheMissing(RuntimeError):
    pass


def vintage_dir(cache_dir: Path, asof: pd.Timestamp) -> Path:
    return Path(cache_dir) / asof.strftime("%Y-%m-%d")


def save(cache_dir: Path, asof: pd.Timestamp, frames: dict[str, pd.DataFrame], meta: dict) -> Path:
    folder = vintage_dir(cache_dir, asof)
    folder.mkdir(parents=True, exist_ok=True)
    for name, frame in frames.items():
        frame.to_parquet(folder / f"{name}.parquet", index=False)
    manifest = {"asof": asof.strftime("%Y-%m-%d"),
                "pulled_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "series": {name: {"rows": len(f),
                                  "first": str(f["date"].min().date()),
                                  "last": str(f["date"].max().date())} for name, f in frames.items()},
                **meta}
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return folder


def latest_vintage(cache_dir: Path) -> pd.Timestamp:
    folders = sorted(p.name for p in Path(cache_dir).glob("????-??-??") if (p / "manifest.json").exists())
    if not folders:
        raise CacheMissing(f"no market data in {cache_dir}; run `refresh` first")
    return pd.Timestamp(folders[-1])


def load(cache_dir: Path, asof: pd.Timestamp) -> tuple[dict[str, pd.DataFrame], dict]:
    folder = vintage_dir(cache_dir, asof)
    manifest_path = folder / "manifest.json"
    if not manifest_path.exists():
        raise CacheMissing(f"no market data vintage at {folder}; run `refresh --asof {asof.date()}`")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    frames = {name: pd.read_parquet(folder / f"{name}.parquet") for name in manifest["series"]}
    for frame in frames.values():
        frame["date"] = pd.to_datetime(frame["date"])
    return frames, manifest
