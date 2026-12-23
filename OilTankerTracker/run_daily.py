"""Daily run: snapshot the global oil tanker fleet and rebuild voyages.

    python -m OilTankerTracker.run_daily            # normal daily run
    python -m OilTankerTracker.run_daily --force    # even if a snapshot was taken < 3 h ago
    python -m OilTankerTracker.run_daily --rebuild-only   # no Bloomberg: recompute from stored snapshots
    python -m OilTankerTracker.run_daily --check-fields   # which BSRCH fields Bloomberg still accepts
    python -m OilTankerTracker.run_daily --no-fixtures    # skip the crude fixtures search
    python -m OilTankerTracker.run_daily --no-prices      # skip the price/freight top-up

Run with env_local (xbbg + plotly + pyarrow) and the Terminal logged in.
Writes to output/oil_tankers/ (see config.py for every file).
"""

from __future__ import annotations

import argparse
import logging
import sys
import time

import pandas as pd

from OilTankerTracker import config as C
from OilTankerTracker import fixtures, prices, registry, report, snapshot, tpd, voyages

log = logging.getLogger("oiltracker")


def run(force=False, rebuild_only=False, with_tpd=True, with_fixtures=True, with_prices=True) -> dict:
    summary: dict = {}
    prev_time = snapshot.last_snapshot_time()
    changes = pd.DataFrame(columns=["imo", "snapshot_time", "field", "old", "new"])
    if not rebuild_only:
        now = pd.Timestamp.now(tz="UTC")
        if (prev_time is not None and not force
                and now - prev_time < pd.Timedelta(hours=C.MIN_HOURS_BETWEEN_SNAPSHOTS)):
            log.info("Last snapshot %s is under %d h old; nothing to do (use --force).",
                     prev_time, C.MIN_HOURS_BETWEEN_SNAPSHOTS)
            return {"skipped": True}
        snap, summary = snapshot.take()
        path = snapshot.save(snap)
        log.info("snapshot %s: %d ships in %.0f s -> %s", summary["snapshot_time"], summary["rows"],
                 summary["seconds"], path)
        reg, changes = registry.update(registry.load(), snap)
        registry.save(reg, changes)
        log.info("registry: %d ships, %d changes", len(reg), len(changes))
        if with_tpd:
            try:
                summary["tpd"] = tpd.pull_all()
            except Exception as exc:  # port visits are optional; never lose the snapshot for them
                log.exception("TPD pull failed: %s", exc)
        if with_fixtures:
            try:
                summary["fixtures"] = fixtures.pull_all()
            except Exception as exc:  # optional too
                log.exception("fixtures pull failed: %s", exc)
        if with_prices:
            try:
                summary["prices"] = prices.update()
                log.info("prices: %s", summary["prices"])
            except Exception as exc:  # optional too
                log.exception("price pull failed: %s", exc)
    else:
        files = snapshot.list_snapshots()
        if not files:
            raise SystemExit("No stored snapshots to rebuild from.")
        snap = pd.read_parquet(files[-1])
        prev_time = (pd.read_parquet(files[-2], columns=["snapshot_time"])["snapshot_time"].iloc[0]
                     if len(files) > 1 else None)

    t0 = time.time()
    snaps = snapshot.load_all(columns=voyages.OBS_COLS)
    calls, voy = voyages.rebuild(snaps)
    calls.to_parquet(C.PORT_CALLS_FILE, index=False)
    voy.to_parquet(C.VOYAGES_FILE, index=False)
    summary["n_snapshots"] = len(snapshot.list_snapshots())
    log.info("rebuilt %d port calls, %d voyages from %d snapshots in %.0f s",
             len(calls), len(voy), summary["n_snapshots"], time.time() - t0)

    fix = fixtures.load()
    html = report.build(snap, calls, voy, changes, prev_time, summary, fix=fix, px=prices.load())
    try:  # supply-side features for OilRouteModel; history only exists from the tracker's first day
        from OilTankerTracker import features_log
        n = features_log.append(features_log.daily_features(snap, voy, fix))
        log.info("daily features -> %s (%d rows)", features_log.FEATURES_FILE, n)
    except Exception as exc:  # never lose the report for it
        log.exception("daily features failed: %s", exc)
    C.REPORT_DIR.mkdir(parents=True, exist_ok=True)
    report.write_assets(C.REPORT_DIR)
    t = snap["snapshot_time"].iloc[0]
    out = C.REPORT_DIR / f"oil_tankers_{t:%Y-%m-%d_%H%M}.html"
    out.write_text(html, encoding="utf-8")
    (C.REPORT_DIR / "oil_tankers_latest.html").write_text(html, encoding="utf-8")
    log.info("report -> %s", out)
    summary["report"] = str(out)
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--force", action="store_true")
    p.add_argument("--rebuild-only", action="store_true")
    p.add_argument("--no-tpd", action="store_true", help="skip the TPD:DEX port-visit searches")
    p.add_argument("--no-fixtures", action="store_true", help="skip the crude fixtures search")
    p.add_argument("--no-prices", action="store_true", help="skip the price and freight top-up")
    p.add_argument("--check-fields", action="store_true")
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        stream=sys.stdout)
    if a.check_fields:
        from OilTankerTracker import bbg
        bad = [f for f, ok in bbg.check_fields().items() if not ok]
        print("All fields accepted." if not bad else f"Rejected fields: {bad}")
        return
    run(force=a.force, rebuild_only=a.rebuild_only, with_tpd=not a.no_tpd, with_fixtures=not a.no_fixtures,
        with_prices=not a.no_prices)


if __name__ == "__main__":
    main()
