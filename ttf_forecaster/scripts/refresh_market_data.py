"""Top up the live store with the latest Bloomberg data before the morning brief (user-authorised, 2026-10-23).

What it pulls, each from a few days before its last stored point to today:
* every forward curve of ``configs/sources/bloomberg.yaml`` already in the store (settle; TTF also volume and open interest),
  plus vendor last-trade dates for newly listed contracts;
* every ``known`` registry series (``configs/sources/bloomberg*.yaml``) that already has a store partition: prices, storage,
  flows, LNG aggregates, freight, power, FX, carbon, implied vol;
* the LNG cargo imports per country (BSRCH TPD:DEX, ``pipelines/lng_imports.pull_all``).

Weather, EFOR, outages and the fleet stay with ``scripts/run_daily_snapshot.py``. Authorisation: live calls run through a
temporary copy of configs/ with ``live_calls_authorised: true``; the committed configs are never changed. Only series and
curves already stored are requested, so nothing new is discovered or added. Values already stored for a day are kept
(``keep_existing``): a late revision of a stored day is not overwritten.

Run from ttf_forecaster/:  ..\\..\\env_local\\Scripts\\python.exe scripts\\refresh_market_data.py [--lookback-days 10]
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import pandas as pd  # noqa: E402

from run_daily_snapshot import authorised_config_dir  # noqa: E402
from ttf_forecaster.data.bloomberg import BloombergConfig, LiveBloombergAdapter  # noqa: E402
from ttf_forecaster.data.storage import ParquetStore  # noqa: E402
from ttf_forecaster.pipelines import lng_imports  # noqa: E402
from ttf_forecaster.pipelines.daily_snapshot import TerminalNotConnected, check_terminal  # noqa: E402
from ttf_forecaster.pipelines.ingest import ingest  # noqa: E402
from ttf_forecaster.settings import load_config  # noqa: E402

STORE = ROOT / "data" / "live"
CURVE_EXTRA_FIELDS = {"TTF": ("settle", "volume", "open_interest")}
# Hubs without vendor last-trade dates in the store: drop rows after the exchange expiry (stale post-expiry prints).
JKM_EXPIRY_DAY = 15


def _last_by_series(store: ParquetStore) -> dict[str, pd.Timestamp]:
    out = {}
    for part in (store.root / "normalised" / "observation").glob("series_id=*"):
        files = list(part.glob("*.parquet"))
        if files:
            ev = pd.concat([pd.read_parquet(f, columns=["event_time"]) for f in files])["event_time"]
            out[part.name.split("=", 1)[1]] = pd.Timestamp(ev.max())
    return out


def _local_day(ts: pd.Series, tz: str = "Europe/Amsterdam") -> pd.Series:
    return ts.dt.tz_convert(tz).dt.tz_localize(None).dt.normalize()


def _published(df: pd.DataFrame) -> pd.DataFrame:
    """Never store a row before its publication time (e.g. today's settle requested intraday): stored values are kept on
    re-delivery, so an early, non-final value would block the real one."""
    return df.loc[df["publication_time"] <= pd.Timestamp.now(tz="UTC")]


def _drop_post_expiry(df: pd.DataFrame, meta: pd.DataFrame, hub: str) -> tuple[pd.DataFrame, int]:
    day = _local_day(df["trade_date"])
    if hub == "JKM":
        ds = _local_day(df["delivery_start"]).dt.to_period("M").dt.to_timestamp()
        ltd = (ds - pd.offsets.MonthBegin(1)) + pd.Timedelta(days=JKM_EXPIRY_DAY - 1)
    else:
        m = meta.loc[meta["hub"] == hub].set_index("contract_id")["last_trade_date"]
        if m.empty:
            return df, 0
        ltd = _local_day(df["contract_id"].map(m))
    bad = ltd.notna() & (day > ltd)
    return df.loc[~bad], int(bad.sum())


def refresh_curves(adapter: LiveBloombergAdapter, store: ParquetStore, cfg: BloombergConfig, lookback: int,
                   today: date) -> dict[str, object]:
    meta = store.read_normalised("contract_metadata")
    report: dict[str, object] = {}
    for hub, spec in cfg.curves.items():
        part = store.root / "normalised" / "curve" / f"hub={hub}"
        if spec.status != "known" or not part.exists():
            continue
        last = pd.concat([pd.read_parquet(f, columns=["trade_date"]) for f in part.glob("*.parquet")])["trade_date"].max()
        start = (last.tz_convert("Europe/Amsterdam") - pd.Timedelta(days=lookback)).date()
        df = adapter.get_curve_snapshot(hub, start, today, fields=CURVE_EXTRA_FIELDS.get(hub, ("settle",)))
        df = _published(df.loc[df["tenor_type"] == "M"])  # the store keeps monthly contracts only
        df, dropped = _drop_post_expiry(df, meta, hub)
        s = ingest(lambda f=df: f, store, kind="curve", source="bloomberg", raw_name=f"refresh_{hub.lower()}_curve_{today}",
                   keep_adapter_ingestion_time=True, fail_on_quality=False, on_conflict="keep_existing")
        new_ids = sorted(set(df["contract_id"]) - set(meta["contract_id"]))
        n_meta = 0
        if new_ids and (meta["hub"] == hub).any():  # only hubs whose expiries we already keep from the vendor
            cm = adapter.get_contract_metadata(new_ids)
            n_meta = int(ingest(lambda f=cm: f, store, kind="contract_metadata", source="bloomberg",
                                raw_name=f"refresh_{hub.lower()}_meta_{today}", fail_on_quality=False,
                                on_conflict="keep_existing").n_written)
        report[hub] = {"from": str(start), "rows": len(df), "written": int(s.n_written), "post_expiry_dropped": dropped,
                       "last_trade_day": str(_local_day(df["trade_date"]).max().date()) if len(df) else None,
                       "new_contracts": new_ids, "metadata_written": n_meta}
        print(f"curve {hub}: {report[hub]}", flush=True)
    return report


def _history_from(spec, cfg_dir: str) -> pd.Timestamp:
    entry = (load_config(f"sources/{Path(spec.source_file).stem}", cfg_dir).get("series") or {}).get(spec.series_id) or {}
    return pd.Timestamp(str(entry.get("history_from") or "2015-01-01"), tz="Europe/Amsterdam")


def refresh_series(adapter: LiveBloombergAdapter, store: ParquetStore, cfg: BloombergConfig, lookback: int,
                   today: date, new_prefixes: tuple[str, ...] = ()) -> dict[str, object]:
    """Top up stored series; ``new_prefixes`` also backfills known series not stored yet whose id starts with one of
    them, from their ``history_from`` (explicit, so a run never pulls unrelated registered series)."""
    last = _last_by_series(store)
    todo = {sid: last[sid] for sid, spec in cfg.series.items() if spec.is_known and sid in last}
    for sid, spec in cfg.series.items():
        if new_prefixes and spec.is_known and sid not in last and sid.startswith(new_prefixes):
            todo[sid] = _history_from(spec, str(cfg.config_dir)) + pd.Timedelta(days=lookback)
    report: dict[str, object] = {"requested": len(todo), "written": 0, "failed": {}, "advanced": 0}
    for i, (sid, ts) in enumerate(sorted(todo.items())):
        start = (ts.tz_convert("Europe/Amsterdam") - pd.Timedelta(days=lookback)).date()
        if start > today:
            continue
        try:
            df = _published(adapter.get_historical_series([sid], start, today))
            s = ingest(lambda f=df: f, store, kind="observation", source="bloomberg", raw_name=f"refresh_{sid}_{today}",
                       keep_adapter_ingestion_time=True, fail_on_quality=False, on_conflict="keep_existing")
            report["written"] = int(report["written"]) + int(s.n_written)
            if len(df) and df["event_time"].max() > ts:
                report["advanced"] = int(report["advanced"]) + 1
        except Exception as exc:  # one bad series must not stop the refresh; it is reported
            report["failed"][sid] = f"{type(exc).__name__}: {str(exc)[:160]}"
        if (i + 1) % 50 == 0:
            print(f"series {i + 1}/{len(todo)}", flush=True)
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lookback-days", type=int, default=10)
    ap.add_argument("--skip-curves", action="store_true")
    ap.add_argument("--skip-series", action="store_true")
    ap.add_argument("--skip-imports", action="store_true")
    ap.add_argument("--new-prefix", action="append", default=[], metavar="PREFIX",
                    help="also backfill known series not stored yet whose id starts with PREFIX (repeatable)")
    args = ap.parse_args(argv)
    try:
        check_terminal()
    except TerminalNotConnected as exc:
        print(f"ERROR {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC: {exc}", file=sys.stderr, flush=True)
        return 2
    cfg_dir = authorised_config_dir()
    cfg = BloombergConfig.load(str(cfg_dir))
    adapter = LiveBloombergAdapter(cfg, config_dir=str(cfg_dir))
    store = ParquetStore(STORE)
    today = datetime.now(timezone.utc).date()
    report: dict[str, object] = {"run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    if not args.skip_curves:
        report["curves"] = refresh_curves(adapter, store, cfg, args.lookback_days, today)
    if not args.skip_series:
        report["series"] = refresh_series(adapter, store, cfg, args.lookback_days, today, tuple(args.new_prefix))
        print(f"series: {json.dumps({k: v for k, v in report['series'].items() if k != 'failed'})}; "
              f"failed {len(report['series']['failed'])}", flush=True)
    if not args.skip_imports:
        from xbbg import blp  # noqa: PLC0415 - authorised live request only

        def _write_keep(obs: pd.DataFrame, store_: ParquetStore, raw_name: str) -> int:
            # A cargo reported late for an already-stored day would change that day's total; the stored value is kept
            # (as for every other series here). The side cargo table still records the late cargo.
            if obs.empty:
                return 0
            return int(ingest(lambda f=obs: f, store_, kind="observation", source="bloomberg_bsrch_tpd_dex",
                              raw_name=raw_name, keep_adapter_ingestion_time=True, fail_on_quality=False,
                              on_conflict="keep_existing").n_written)

        lng_imports._write = _write_keep  # type: ignore[assignment]
        try:
            r = lng_imports.pull_all(store, lambda key: blp.bsrch("TPD:DEX", {"BIKEY": key}),
                                     load_config("sources/lng_bsrch", str(cfg_dir)))
            report["lng_imports"] = {k: r[k] for k in ("cargoes_total", "country_rows", "calendar")}
        except Exception as exc:
            report["lng_imports"] = f"FAILED {type(exc).__name__}: {exc}"
        print(f"lng imports: {report['lng_imports']}", flush=True)
    log_dir = STORE / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / f"refresh_market_data_{today}.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    load_config.cache_clear()
    return 0


if __name__ == "__main__":
    sys.exit(main())
