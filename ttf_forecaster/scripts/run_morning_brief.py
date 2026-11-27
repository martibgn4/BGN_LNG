"""Morning brief in one go: refresh the market data from Bloomberg, then build the HTML brief.

1. ``scripts/refresh_market_data.py`` (live Bloomberg through a temporary authorised config; ~6 min), run as a separate
   process so its authorised config never touches the build; then weather runs, EEX DE/FR power settles
   (``scripts/pull_power_forwards.py``), SMARD hourly power (``scripts/pull_smard.py``), liquefaction and the JKM MOC tape;
2. ``ttf_forecaster.brief.report.build`` (read-only, ~40 s) -> ``outputs/brief/lng_brief_<date>.html``.

If the refresh fails (e.g. exit 2: the Bloomberg Terminal is not logged in), the brief is still built from the data
already stored and its "Data freshness" table flags what is stale; ``--strict`` stops instead. Exit code: 0 when both
steps succeeded, 1 when the brief was built on stale data, 2/3 when nothing was built.

Run from ttf_forecaster/:  ..\\..\\env_local\\Scripts\\python.exe scripts\\run_morning_brief.py [--skip-refresh] [--strict] [--open]
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
import webbrowser
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _say(msg: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--skip-refresh", action="store_true", help="build from the data already stored (no Bloomberg calls)")
    ap.add_argument("--strict", action="store_true", help="do not build the brief if the refresh fails")
    ap.add_argument("--open", action="store_true", help="open the brief in the default browser when done")
    ap.add_argument("--lookback-days", type=int, default=10, help="passed to the refresh")
    args = ap.parse_args(argv)

    refresh_rc = 0
    if not args.skip_refresh:
        _say("1/2 refreshing market data from Bloomberg (about 6 minutes)...")
        t0 = time.time()
        refresh_rc = subprocess.call([sys.executable, str(ROOT / "scripts" / "refresh_market_data.py"),
                                      "--lookback-days", str(args.lookback_days)], cwd=ROOT)
        if refresh_rc == 0:
            _say(f"refresh done in {time.time() - t0:.0f} s")
        else:
            why = "Bloomberg Terminal not connected" if refresh_rc == 2 else f"exit code {refresh_rc}"
            _say(f"REFRESH FAILED ({why})")
            if args.strict:
                _say("--strict: brief not built")
                return 2
            _say("building the brief from the data already stored; stale inputs are flagged in it")
    else:
        _say("1/2 refresh skipped")

    if not args.skip_refresh and refresh_rc == 0:
        _say("weather: BSRCH COMDTY:WEATHER runs not yet stored (last 7 days) and recent actuals...")
        try:
            from xbbg import blp  # noqa: PLC0415

            from ttf_forecaster.data.storage import ParquetStore  # noqa: PLC0415
            from ttf_forecaster.pipelines import bsrch_weather  # noqa: PLC0415

            w = bsrch_weather.daily(datetime.utcnow().date(), ParquetStore(ROOT / "data" / "live"),
                                    lambda d, o: blp.bsrch(d, o))
            _say(f"weather done: runs {w['runs_pulled'] or 'none missing'}, {w['forecast_rows']} forecast rows, "
                 f"{w['observation_rows']} actual rows, {len(w['failures'])} failures")
        except Exception as exc:  # the brief still builds; the freshness table flags stale weather
            _say(f"weather FAILED: {type(exc).__name__}: {exc}")
        _say("power forwards: EEX DE/FR settles (Bloomberg)...")
        rc = subprocess.call([sys.executable, str(ROOT / "scripts" / "pull_power_forwards.py")], cwd=ROOT)
        _say("power forwards done" if rc == 0 else f"power forwards FAILED (exit {rc}); using the stored settles")
    if not args.skip_refresh:
        _say("SMARD: hourly day-ahead prices and German generation (public API)...")
        rc = subprocess.call([sys.executable, str(ROOT / "scripts" / "pull_smard.py")], cwd=ROOT)
        _say("SMARD done" if rc == 0 else f"SMARD pull FAILED (exit {rc}); using the stored hours")
        if os.environ.get("SPGCI_USERNAME") and os.environ.get("SPGCI_PASSWORD"):
            _say("liquefaction: snapshotting S&P Global trains table via the API...")
            rc = subprocess.call([sys.executable, str(ROOT / "scripts" / "pull_liquefaction.py"), "--api"], cwd=ROOT)
            _say("liquefaction snapshot done" if rc == 0 else f"liquefaction snapshot FAILED (exit {rc}); using the last one")
        else:
            _say("liquefaction: SPGCI_USERNAME/SPGCI_PASSWORD not set, using the last stored snapshot")
        # The desk report pulls this tape every day with its own login, so fall back to it when the environment has none.
        _say("JKM MOC: pulling the Platts eWindow tape...")
        extra = [] if os.environ.get("SPGCI_USERNAME") and os.environ.get("SPGCI_PASSWORD") else ["--desk-credentials"]
        rc = subprocess.call([sys.executable, str(ROOT / "scripts" / "pull_jkm_moc.py"), *extra], cwd=ROOT)
        _say("JKM MOC tape done" if rc == 0 else f"JKM MOC pull FAILED (exit {rc}); using the last stored tape")

    _say("2/2 building the brief...")
    t0 = time.time()
    try:
        from ttf_forecaster.brief.report import build  # noqa: PLC0415

        path = build()
    except Exception as exc:  # report and fail clearly; the refreshed data stays in the store
        _say(f"BRIEF BUILD FAILED: {type(exc).__name__}: {exc}")
        return 3
    _say(f"brief written in {time.time() - t0:.0f} s: {path}")
    if args.open:
        webbrowser.open(path.as_uri())
    return 0 if refresh_rc == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
