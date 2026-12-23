"""Top up the EEX German/French power futures settles for the morning brief's Power Mix section (D-080).

    ..\\..\\env_local\\Scripts\\python.exe scripts\\pull_power_forwards.py

Live Bloomberg (Desktop API), read-only, specific contracts only (configs/sources/eex_power.yaml). The first run pulls
~400 days per contract (about a minute); later runs re-request the last 10 days. Exit 2 when the Terminal is not
connected. Writes data/live/side/power_forwards.parquet and power_forward_contracts.parquet (git-ignored).
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ttf_forecaster.data import power_forwards as pf  # noqa: E402
from ttf_forecaster.pipelines.daily_snapshot import TerminalNotConnected, check_terminal  # noqa: E402


def main() -> int:
    try:
        check_terminal()
    except TerminalNotConnected as exc:
        print(f"ERROR {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC: {exc}", file=sys.stderr, flush=True)
        return 2
    from xbbg import blp  # noqa: PLC0415 - live, read-only

    with pf.patient_xbbg():
        rep = pf.pull(blp.bdp, blp.bdh, ROOT / "data" / "live")
    print(json.dumps(rep, default=str), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
