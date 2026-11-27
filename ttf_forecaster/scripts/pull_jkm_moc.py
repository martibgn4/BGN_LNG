"""Snapshot the Platts JKM MOC tape (eWindow, Asia LNG derivatives) into the live store for the morning brief.

    ..\\..\\env_local\\Scripts\\python.exe scripts\\pull_jkm_moc.py [--desk-credentials]

Needs SPGCI_USERNAME / SPGCI_PASSWORD in the environment, or --desk-credentials for the S&P login of the desk report
(Data/lng_report/platts.py). Replaces the stored tape with the full history (~16 s).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ttf_forecaster.data import jkm_moc as moc  # noqa: E402
from ttf_forecaster.data import liquefaction as liq  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--desk-credentials", action="store_true",
                    help="use the S&P login of the desk report (Data/lng_report/platts.py) instead of the environment")
    args = ap.parse_args(argv)
    try:
        creds = liq.desk_credentials(ROOT.parent) if args.desk_credentials else (None, None)
        df = moc.from_api(*creds)
    except liq.CredentialsMissing as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    path = moc.save(df, ROOT / "data" / "live")
    print(f"{len(df)} MOC trades, {df['update_time'].dt.date.nunique()} sessions, "
          f"{df['update_time'].min():%Y-%m-%d} .. {df['update_time'].max():%Y-%m-%d} -> {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
