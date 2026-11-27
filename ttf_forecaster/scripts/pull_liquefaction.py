"""Snapshot the S&P Global (Platts) liquefaction trains table into the live store for the morning brief.

    ..\\..\\env_local\\Scripts\\python.exe scripts\\pull_liquefaction.py --api
    ..\\..\\env_local\\Scripts\\python.exe scripts\\pull_liquefaction.py --from-workbook C:\\path\\LNG_Liquefaction1.xlsx

--api needs SPGCI_USERNAME / SPGCI_PASSWORD (and SPGCI_APPKEY if required) in the environment. --from-workbook reads the
cached values of the Platts Excel add-in workbook (no formula or macro is run). Each run appends a snapshot.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ttf_forecaster.data import liquefaction as liq  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--api", action="store_true")
    g.add_argument("--from-workbook", metavar="XLSX")
    ap.add_argument("--desk-credentials", action="store_true",
                    help="with --api: use the S&P login of the desk report (Data/lng_report/platts.py) instead of the environment")
    args = ap.parse_args(argv)
    try:
        if args.api:
            creds = liq.desk_credentials(ROOT.parent) if args.desk_credentials else (None, None)
            df = liq.from_api(*creds)
        else:
            df = liq.from_workbook(args.from_workbook)
    except liq.CredentialsMissing as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    src = "spgci_api" if args.api else f"workbook:{Path(args.from_workbook).name}"
    path = liq.save_snapshot(df, ROOT / "data" / "live", src)
    print(f"{len(df)} trains, capacity known for {int(df['capacity_mtpa'].notna().sum())}, "
          f"data modified up to {df['modifiedDate'].max()} -> {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
