"""Top up the SMARD hourly side table (DE-LU / FR day-ahead prices, German generation by fuel) for the morning brief.

    ..\\..\\env_local\\Scripts\\python.exe scripts\\pull_smard.py

Public SMARD chart-data API (no key; configs/sources/smard.yaml). Re-reads the last 21 days (~10 s) and overwrites the
stored hours with SMARD's latest values. Writes data/live/side/smard_hourly.parquet (git-ignored).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ttf_forecaster.data import smard  # noqa: E402


def main() -> int:
    try:
        rep = smard.pull(ROOT / "data" / "live")
    except Exception as exc:  # network down: the brief uses the stored table and flags it stale
        print(f"ERROR: SMARD pull failed: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return 1
    print(json.dumps(rep), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
