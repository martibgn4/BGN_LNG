"""Pull weekly Commitments of Traders positions and daily front/second futures. Live Bloomberg.

    ..\\..\\env_local\\Scripts\\python.exe scripts\\pull_cot.py [start]

Tickers found with //blp/instruments (2026-10-23), futures+options combined reports:
  HH     CFTC disaggregated, NYMEX natural gas (CFCDO* family, NYMONOIN open interest)
  Brent  ICE Futures Europe COT, Brent crude (ICCBB* family)
  TTF    ICE Endex MiFID II weekly position report, Dutch TTF (IU60* family, contracts);
         there is no open-interest ticker, so OI = the sum of category longs.
Output: data_cache/cot/cot_weekly.parquet (date x ticker, Bloomberg's as-of date),
data_cache/cot/futures_daily.parquet, data_cache/cot/meta.csv (descriptions, last update).
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from xbbg import blp

ROOT = Path(__file__).resolve().parents[1]

COT = {
    # market: {name: ticker}
    "HH": {"mm_net": "CFCDOMMN", "mm_long": "CFCDOMML", "mm_short": "CFCDOMMS", "pm_net": "CFCDOPMN",
           "sd_net": "CFCDOSWN", "or_net": "CFCDOORN", "oi": "NYMONOIN"},
    "Brent": {"mm_net": "ICCBBMMN", "mm_long": "ICCBBMML", "mm_short": "ICCBBMMS", "pm_net": "ICCBBPMN",
              "sd_net": "ICCBBSWN", "or_net": "ICCBBORN", "nr_net": "ICCBBNRN", "oi": "ICCBBOIN"},
    "TTF": {"mm_net": "IU60VSQW", "mm_long": "IU60MHZA", "mm_short": "IU60GKLQ",      # investment funds
            "pm_net": "IU60WADG", "pm_long": "IU60VDQG",                            # commercial undertakings
            "sd_net": "IU60OHYS", "sd_long": "IU60LTIS",                            # investment firms / credit inst.
            "or_net": "IU60LGHP", "or_long": "IU60AEGX",                            # other financial
            "eu_net": "IU60MHIR", "eu_long": "IU60MXKT"},                           # Directive 2003/87/EC operators
}
FUT = ["NG1 Comdty", "NG2 Comdty", "CO1 Comdty", "CO2 Comdty", "TZT1 Comdty", "TZT2 Comdty"]


def main():
    start = sys.argv[1] if len(sys.argv) > 1 else "2006-01-01"
    end = pd.Timestamp.today().strftime("%Y-%m-%d")
    out = ROOT / "data_cache" / "cot"
    out.mkdir(parents=True, exist_ok=True)
    tick = {f"{m}_{k}": f"{t} Index" for m, d in COT.items() for k, t in d.items()}
    meta = blp.bdp(list(tick.values()), ["NAME", "LAST_UPDATE_DT", "PX_LAST"])
    meta.to_csv(out / "meta.csv")
    print(meta.to_string())
    w = blp.bdh(list(tick.values()), "PX_LAST", start_date=start, end_date=end)
    w.columns = [c[0] for c in w.columns]
    w = w.rename(columns={v: k for k, v in tick.items()})
    w.index = pd.to_datetime(w.index)
    w.to_parquet(out / "cot_weekly.parquet")
    print("\nCOT rows", len(w), "\n", w.notna().sum().to_string(), "\nfirst valid:\n",
          w.apply(lambda s: s.first_valid_index()).to_string())
    print("weekday of as-of dates:", pd.Series(w.index.dayofweek).value_counts().to_dict())
    # One ticker per request: a multi-ticker bdh over 20 years came back empty (2026-10-23).
    parts = {}
    for t in FUT:
        d = blp.bdh(t, "PX_SETTLE", start_date=start, end_date=end)
        parts[t.split()[0]] = d.iloc[:, 0] if not d.empty else pd.Series(dtype=float)
    f = pd.DataFrame(parts)
    f.index = pd.to_datetime(f.index)
    f.to_parquet(out / "futures_daily.parquet")
    print("\nfutures rows", len(f), f.notna().sum().to_string())


if __name__ == "__main__":
    main()
