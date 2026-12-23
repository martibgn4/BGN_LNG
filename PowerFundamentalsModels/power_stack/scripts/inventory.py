"""Build the data inventory (brief Section 3) from the cached raw files, plus first data checks.

Run from power_stack/:  python -m scripts.inventory
Writes data/inventory.csv and prints the checks that need no model (DST counts, SMARD vs Bloomberg).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src import data_bloomberg as bb
from src import data_plants, data_smard
from src.units import BERLIN

ROOT = Path(__file__).resolve().parents[1]
rows = []


def add(need, source, ident, field, unit, s, note=""):
    s = s.dropna()
    first = s.index.min() if len(s) else None
    last = s.index.max() if len(s) else None
    fmt = lambda t: "" if t is None else (t.tz_convert(BERLIN).strftime("%Y-%m-%d %H:%M") if getattr(t, "tz", None) else pd.Timestamp(t).strftime("%Y-%m-%d"))
    rows.append({"need": need, "source": source, "ticker_or_endpoint": ident, "field": field, "unit": unit,
                 "first": fmt(first), "last": fmt(last), "rows": len(s), "note": note})


# ---------------------------------------------------------------- Bloomberg
fut = pd.read_parquet(bb.RAW / "futures_settlements.parquet")
res = pd.read_csv(bb.RAW / "futures_contracts.csv")
for name, (root, kind, unit, desc) in bb.FUTURES.items():
    f = fut[fut.series == name].set_index("date")["px_settle"]
    r = res[res.series == name]
    add(name, "Bloomberg", f"{root}<code><yy> Comdty ({r.resolved.sum()} contracts {r.period.iloc[0]}..{r.period.iloc[-1]})",
        "PX_SETTLE", unit, f, desc)
wk = pd.read_parquet(bb.RAW / "weekly_settlements.parquet")
for name, (root, desc) in bb.WEEKLY.items():
    f = wk[wk.series == name].set_index("date")["px_settle"]
    add(name, "Bloomberg", f"{root}<ww>W<yy> Comdty ({wk[wk.series == name].ticker.nunique()} contracts)", "PX_SETTLE",
        "EUR/MWh", f, desc)
spot = pd.read_parquet(bb.RAW / "spot_daily.parquet")
for name, (t, fld, unit, desc) in bb.SPOT.items():
    add(name, "Bloomberg", t, fld, unit, spot[name], desc)
h = pd.read_parquet(bb.RAW / "de_da_hourly_bbg.parquet").iloc[:, 0]
add("DE-LU day-ahead hourly", "Bloomberg", "LPXBHR01..24 + LPXBHR25 (repeated DST hour) Index", "PX_LAST", "EUR/MWh", h,
    "Epex Spot Germany Day-Ahead Auction Price, per-hour daily tickers mapped to UTC")
q = pd.read_parquet(bb.RAW / "de_da_qh_bbg.parquet").iloc[:, 0]
add("DE-LU day-ahead 15-min", "Bloomberg", "DEDAQH01..96 + DEDAQ97..100 Index", "PX_LAST", "EUR/MWh", q,
    "Epex Spot Germany Day-Ahead Auction, per-quarter-hour daily tickers mapped to UTC")
fl = pd.read_parquet(bb.RAW / "flows_net_daily_bbg.parquet")
for c in fl.columns:
    add(f"Net physical flow DE->{c} (daily avg)", "Bloomberg", f"{bb.FLOW_BORDERS[c]} Index", "PX_LAST", "MW", fl[c])
out = pd.read_parquet(bb.RAW / "outages_de_bsrch.parquet").set_index("Applicable Date")
out.index = pd.to_datetime(out.index)
add("DE unavailable capacity by fuel (REMIT, daily)", "Bloomberg BSRCH", "ASSET_OUTAGE:POWER_PLANT LOCATION=DE STACK=FALSE",
    "fuel columns", "MW", out["Lignite"], "rolling 1y history + ~2y forward plan; no vintages before today")

# ---------------------------------------------------------------- SMARD
sm = {}
for res_, start in (("hour", "2023-01-01"), ("quarterhour", "2025-09-29")):
    p = data_smard.RAW / f"smard_{res_}_from_{start}.parquet"
    if p.exists():
        sm[res_] = pd.read_parquet(p)
for fid, (name, unit, label) in data_smard.SERIES.items():
    for res_, df in sm.items():
        if name in df:
            add(f"{name} ({res_})", "SMARD", f"chart_data/{fid}/DE-LU/{res_}", label, unit, df[name])
cap = data_smard.pull_capacity()
for c in cap.columns:
    add(f"Installed capacity {c}", "SMARD", "download-center module 300xxxx (annual)", c, "MW",
        cap[c].set_axis(pd.to_datetime(cap.index.astype(str))))

# ---------------------------------------------------------------- plants
pl = data_plants.load()
rows.append({"need": "Plant list", "source": "Bundesnetzagentur Kraftwerksliste (MaStR, Datenstand 05.11.2026)",
             "ticker_or_endpoint": "Kraftwerksliste_CSV.csv", "field": "Nettonennleistung_MW", "unit": "MW",
             "first": "", "last": "2026-11-05", "rows": len(pl), "note": "units >=10 MW; status incl. reserves"})

rows.append({"need": "Solar capacity monthly net additions", "source": "Bundesnetzagentur EE-Statistik (MaStR)",
             "ticker_or_endpoint": "EEStatistikMaStR_XLS.xlsx, Tab. 1", "field": "Nettozubau Bruttoleistung", "unit": "MW",
             "first": "2025-10-01", "last": "2026-10-01", "rows": 13, "note": "last 13 months only"})

inv = pd.DataFrame(rows)
inv.to_csv(ROOT / "data" / "inventory.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 300); pd.set_option("display.max_colwidth", 70)
print(inv.drop(columns=["note"]).to_string())

# ---------------------------------------------------------------- first checks
print("\n== DST: periods per local day (DE-LU price)")
for nm, s, f in (("BBG hourly", h, "h"), ("BBG 15-min", q, "15min")):
    loc = s.index.tz_convert(BERLIN)
    cnt = s.groupby(loc.date).size()
    print(nm, cnt.value_counts().sort_index().to_dict())
    bad = cnt[(cnt != (96 if f == "15min" else 24))]
    print("  non-standard days:", {str(k): int(v) for k, v in bad.items()})
if "hour" in sm:
    sp = sm["hour"]["price_de_lu"]
    j = pd.concat([h.rename("bbg"), sp.rename("smard")], axis=1).dropna()
    j = j[j.index < pd.Timestamp("2025-10-01", tz=BERLIN)]
    print("\n== Bloomberg vs SMARD hourly DE-LU (pre 15-min MTU):", len(j), "hours, max |diff|",
          round((j.bbg - j.smard).abs().max(), 3), " share equal(<0.01):", round(((j.bbg - j.smard).abs() < 0.01).mean(), 4))
    loc = sp.index.tz_convert(BERLIN)
    for y in (2023, 2024, 2025):
        sel = sp[loc.year == y]
        print(f"   SMARD {y}: mean {sel.mean():.2f} EUR/MWh, negative hours {(sel < 0).sum()}, zero {(sel == 0).sum()}, n={len(sel)}")
