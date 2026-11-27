"""Pull Bloomberg weather through BSRCH (``data/weather_bsrch.py``) into the live store: forecast runs and actuals.

Replaces the Excel-dependent BQL route in the daily snapshot (same data, same series; see the data module). Every
(location, run, model type) is one BSRCH request; rows already stored for a key are kept (``keep_existing``), so re-runs and
the overlap with BQL-sourced rows are harmless.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any

import pandas as pd

from ttf_forecaster.data import weather_bql as wb
from ttf_forecaster.data import weather_bsrch as ws
from ttf_forecaster.data.storage import Store
from ttf_forecaster.logging_config import get_logger
from ttf_forecaster.pipelines.ingest import ingest

log = get_logger(__name__)


@dataclass
class PullSummary:
    rows: int = 0
    requests: int = 0
    failures: list[str] = field(default_factory=list)


def _write(frame: pd.DataFrame, store: Store, kind: str, raw_name: str) -> int:
    s = ingest(lambda f=frame: f, store, kind=kind, source=ws.SOURCE, raw_name=raw_name, keep_adapter_ingestion_time=True,
               fail_on_quality=False, on_conflict="keep_existing")
    return int(s.n_written)


def pull_forecasts(first: date, last: date, store: Store, runner: ws.Runner, *,
                   locations: tuple[str, ...] = tuple(ws.LOCATIONS), summary: PullSummary | None = None) -> PullSummary:
    """Every 00Z run from ``first`` to ``last``, every model type of ``weather_bql.FORECAST_BUNDLES``, every location."""
    summary = summary or PullSummary()
    now = pd.Timestamp.now(tz="UTC")
    run = first
    while run <= last:
        frames = []
        for est_source, bundle in wb.FORECAST_BUNDLES.items():
            for model_type, member in bundle:
                for loc in locations:
                    summary.requests += 1
                    try:
                        raw = runner(ws.DOMAIN, ws.forecast_options(loc, run, est_source, model_type))
                        if raw is None or raw.empty:
                            summary.failures.append(f"{run} {est_source} {model_type} {loc}: empty")
                            continue
                        frames.append(ws.forecast_frame(raw, loc, run, est_source, model_type, member, now))
                    except Exception as exc:  # one bad request must not stop the run; reported
                        summary.failures.append(f"{run} {est_source} {model_type} {loc}: {type(exc).__name__}: {exc}")
        if frames:
            summary.rows += _write(pd.concat(frames, ignore_index=True), store, "forecast", f"bsrch_weather_fc_{run}")
        log.info("bsrch weather run %s: requests %d rows %d failures %d", run, summary.requests, summary.rows,
                 len(summary.failures))
        run += timedelta(days=1)
    return summary


def pull_actuals(start: date, end: date, store: Store, runner: ws.Runner, *,
                 locations: tuple[str, ...] = tuple(ws.LOCATIONS), summary: PullSummary | None = None) -> PullSummary:
    summary = summary or PullSummary()
    now = pd.Timestamp.now(tz="UTC")
    frames = []
    for loc in locations:
        summary.requests += 1
        try:
            raw = runner(ws.DOMAIN, ws.actual_options(loc, start, end))
            if raw is None or raw.empty:
                summary.failures.append(f"actuals {loc}: empty")
                continue
            frames.append(ws.observation_frame(raw, loc, now))
        except Exception as exc:
            summary.failures.append(f"actuals {loc}: {type(exc).__name__}: {exc}")
    if frames:
        summary.rows += _write(pd.concat(frames, ignore_index=True), store, "observation", f"bsrch_weather_obs_{start}_{end}")
    return summary


def stored_runs(store: Store, sid: str = "weather.nwe.hdd18_degc_day", model: str = "ECMWF_ENSEMBLE_MEAN") -> set[date]:
    """Run dates already in the store (checked on one series/model; every run writes all of them together)."""
    try:
        f = store.read_normalised("forecast", series_ids=[sid])
    except Exception:
        return set()
    f = f.loc[(f["model"] == model) & f["value"].notna()]
    return set(f["issue_time"].dt.tz_convert("UTC").dt.date)


def daily(today: date, store: Store, runner: ws.Runner, *, gap_days: int = 7) -> dict[str, Any]:
    """The daily snapshot step: every run from ``today - gap_days`` to today that is not stored yet (fills days the
    snapshot missed), and actuals for the last ``gap_days + 3`` days."""
    have = stored_runs(store)
    todo = [today - timedelta(days=k) for k in range(gap_days, -1, -1) if today - timedelta(days=k) not in have]
    fc = PullSummary()
    for run in todo:
        pull_forecasts(run, run, store, runner, summary=fc)
    ob = pull_actuals(today - timedelta(days=gap_days + 3), today - timedelta(days=1), store, runner)
    return {"runs_pulled": [str(r) for r in todo], "forecast_rows": fc.rows, "observation_rows": ob.rows,
            "requests": fc.requests + ob.requests, "failures": fc.failures + ob.failures}
