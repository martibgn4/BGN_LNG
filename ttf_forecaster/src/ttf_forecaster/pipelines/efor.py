"""Pull of Bloomberg EFOR forecast runs (BSRCH COMDTY:MODEL) into the store (D-057).

One batch = one (weather model, subtype, init): every registered variant of that weather model and subtype is
requested for that init and written together under one raw name. A batch already in the raw layer is skipped, so
re-runs are idempotent and a missed day is recovered on the next run while the init is still served (~9.5 days).

A batch where some variant returned no rows is NOT written while the init is younger than ``complete_after_hours``
(the vendor may still be producing it); it is retried on the next run. After that it is written with what exists
and the missing variants are reported.
"""
from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from ttf_forecaster.data import efor
from ttf_forecaster.data.storage import Store
from ttf_forecaster.logging_config import get_logger
from ttf_forecaster.pipelines.ingest import already_stored, ingest

log = get_logger(__name__)
COMPLETE_AFTER_HOURS = 24


def batch_name(weather_model: str, subtype: str, init: pd.Timestamp) -> str:
    return f"efor_{weather_model.lower()}_{efor.MEMBERS[subtype]}_init{pd.Timestamp(init):%Y%m%dT%H}"


def pull_window(store: Store, adapter: efor.LiveEforAdapter, *, now: pd.Timestamp | None = None,
                weather_models: Sequence[str] = ("ECMWF", "GFS"),
                complete_after_hours: float = COMPLETE_AFTER_HOURS) -> dict[str, int | list[str]]:
    """Store every served init not yet stored. Returns counts and the batches left incomplete or written partial."""
    cfg = adapter.efor_cfg
    now = pd.Timestamp(now) if now is not None else efor.request_time_now()
    all_variants = efor.variants(cfg)
    report: dict[str, int | list[str]] = {"written": 0, "skipped_stored": 0, "rows": 0, "calls": 0,
                                          "retry_later": [], "partial": []}
    for wm in weather_models:
        for init in efor.init_times(now, cfg, wm):
            for sub in efor.SUBTYPES:
                group = [v for v in all_variants if v.weather_model == wm and v.subtype == sub]
                if not group:
                    continue
                name = batch_name(wm, sub, init)
                if already_stored(store, efor.SOURCE, name):
                    report["skipped_stored"] += 1  # type: ignore[operator]
                    continue
                frames, empty = [], []
                for v in group:
                    raw = adapter.fetch(v, init)
                    report["calls"] += 1  # type: ignore[operator]
                    rows = efor.to_forecast_rows(raw, v, init, cfg, now)
                    (frames.append(rows) if len(rows) else empty.append(v.series_id))
                young = now - init < pd.Timedelta(hours=complete_after_hours)
                if empty and young:
                    report["retry_later"].append(f"{name}: {len(empty)} of {len(group)} empty")  # type: ignore[union-attr]
                    continue
                if not frames:
                    report["partial"].append(f"{name}: no rows at all")  # type: ignore[union-attr]
                    continue
                if empty:
                    report["partial"].append(f"{name}: missing {sorted(empty)}")  # type: ignore[union-attr]
                batch = pd.concat(frames, ignore_index=True)
                res = ingest(lambda f=batch: f, store, kind="forecast", source=efor.SOURCE, raw_name=name,
                             keep_adapter_ingestion_time=True, fail_on_quality=False)
                report["written"] += 1  # type: ignore[operator]
                report["rows"] += int(res.n_written)  # type: ignore[operator]
                log.info("efor batch %s written rows=%s", name, res.n_written)
    return report
