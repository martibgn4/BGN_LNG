"""Bloomberg pull for the Brent spread workbook.

Pulls, as of the last business day before today (no intraday values):
  * the active ICE Brent futures chain (FUT_CHAIN on CO1 Comdty), first N_CONTRACTS months,
    plus any contract named in the existing workbook's Trades sheet (expired ones included),
  * daily PX_SETTLE for each of those contracts from HIST_START,
  * LAST_TRADEABLE_DT for each contract,
  * the generic CO1..CO13 settlements from GENERIC_START, for the long-run regime percentiles,
  * EURUSD (PX_LAST) as the fallback when the workbook's live BDP is not available.

Everything is cached to data_cache/ as CSV with the pull time, so a rebuild without Bloomberg
(--offline) uses the last pull.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
from datetime import date, datetime
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
CACHE = HERE / "data_cache"

N_CONTRACTS = 35            # Feb-27 .. Dec-29 at build time: liquid spread trading sits in the first ~24
HIST_START = "2024-01-02"   # ~3 years of daily settles: 250-day VaR window + EMA burn-in + charts
GENERIC_START = "2010-01-04"
GENERIC = [f"CO{i} Comdty" for i in range(1, 14)]
MONTH_CODES = "FGHJKMNQUVXZ"
MONTH_NAMES = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]

# xbbg 0.10.3 stops reading after ~10 s of cumulative timeouts and returns partial data with no
# error; the timeout kwarg crashes, so patch the pipeline config (same fix as corn_otm_options).
BBG_TIMEOUT_KW = {"timeout": 5000, "max_timeouts": 120}


@contextlib.contextmanager
def patient_xbbg():
    from xbbg.core import pipeline as pl

    names = ("historical_pipeline_config", "reference_pipeline_config")
    orig = {n: getattr(pl, n) for n in names}
    try:
        for n, f in orig.items():
            setattr(pl, n, lambda f=f: dataclasses.replace(f(), **BBG_TIMEOUT_KW))
        yield
    finally:
        for n, f in orig.items():
            setattr(pl, n, f)


def label_to_ticker(label: str) -> str:
    """'FEB27' -> 'COG27 Comdty'."""
    m = MONTH_NAMES.index(label[:3].upper())
    return f"CO{MONTH_CODES[m]}{label[3:5]} Comdty"


def ticker_to_label(ticker: str) -> str:
    """'COG7 Comdty' / 'COG27 Comdty' -> 'FEB27' (single-digit years resolved to 202x)."""
    code = ticker.split()[0][2:]
    m, yr = code[0], code[1:]
    if len(yr) == 1:
        yr = f"2{yr}"
    return f"{MONTH_NAMES[MONTH_CODES.index(m)]}{yr}"


def last_business_day(today: date | None = None) -> pd.Timestamp:
    today = pd.Timestamp(today or date.today()).normalize()
    return today - pd.offsets.BDay(1)


def pull(extra_labels: list[str] | None = None, end: pd.Timestamp | None = None) -> dict:
    from xbbg import blp

    end = end or last_business_day()
    with patient_xbbg():
        chain = blp.bds("CO1 Comdty", "FUT_CHAIN")
        chain_tk = [str(t) for t in chain.iloc[:, 0].tolist()][:N_CONTRACTS]
        labels = [ticker_to_label(t) for t in chain_tk]
        for lab in extra_labels or []:
            if lab not in labels:
                labels.append(lab)
        tickers = [label_to_ticker(l) for l in labels]

        static = blp.bdp(tickers, ["LAST_TRADEABLE_DT"])
        static.columns = [c.upper() for c in static.columns]

        hist = blp.bdh(tickers, "PX_SETTLE", HIST_START, end.strftime("%Y-%m-%d"))
        hist.columns = [c[0] for c in hist.columns]

        gen = blp.bdh(GENERIC, "PX_SETTLE", GENERIC_START, end.strftime("%Y-%m-%d"))
        gen.columns = [c[0] for c in gen.columns]

        fx = blp.bdp(["EURUSD Curncy"], ["PX_LAST"])

    # A big bdh can come back short with no error: check every contract has its last settle.
    missing_last = [t for t in tickers if t in hist.columns and pd.isna(hist[t].iloc[-1])
                    and label_to_ticker(ticker_to_label(t)) in tickers[:len(chain_tk)]]
    dropped = [t for t in tickers if t not in hist.columns]

    prices = pd.DataFrame(index=pd.to_datetime(hist.index))
    for lab, tk in zip(labels, tickers):
        prices[lab] = pd.to_numeric(hist[tk], errors="coerce") if tk in hist.columns else float("nan")
    prices = prices.sort_index()
    prices.index.name = "Date"

    contracts = pd.DataFrame({
        "label": labels,
        "ticker": tickers,
        "last_trade": [pd.to_datetime(static.loc[t, "LAST_TRADEABLE_DT"]) if t in static.index else pd.NaT
                       for t in tickers],
        "active": [l in [ticker_to_label(t) for t in chain_tk] for l in labels],
    })
    generic = gen.reindex(columns=GENERIC).apply(pd.to_numeric, errors="coerce").sort_index()
    generic.index = pd.to_datetime(generic.index)
    generic.index.name = "Date"

    meta = {
        "pulled_at": datetime.now().isoformat(timespec="seconds"),
        "settle_end": end.strftime("%Y-%m-%d"),
        "eurusd": float(fx.iloc[0, 0]),
        "source": "Bloomberg xbbg: FUT_CHAIN(CO1 Comdty), PX_SETTLE, LAST_TRADEABLE_DT, EURUSD Curncy PX_LAST",
        "dropped_tickers": dropped,
        "missing_last_settle": missing_last,
    }
    CACHE.mkdir(exist_ok=True)
    prices.to_csv(CACHE / "brent_settles.csv")
    contracts.to_csv(CACHE / "brent_contracts.csv", index=False)
    generic.to_csv(CACHE / "brent_generic.csv")
    (CACHE / "meta.json").write_text(json.dumps(meta, indent=2))
    return load_cache()


def load_cache() -> dict:
    prices = pd.read_csv(CACHE / "brent_settles.csv", index_col=0, parse_dates=True)
    contracts = pd.read_csv(CACHE / "brent_contracts.csv", parse_dates=["last_trade"])
    generic = pd.read_csv(CACHE / "brent_generic.csv", index_col=0, parse_dates=True)
    meta = json.loads((CACHE / "meta.json").read_text())
    return {"prices": prices, "contracts": contracts, "generic": generic, "meta": meta}


if __name__ == "__main__":
    d = pull()
    p = d["prices"]
    print(d["meta"])
    print(p.shape, p.index.min().date(), p.index.max().date())
    print("missing values per contract:\n", p.isna().sum()[p.isna().sum() > 0])
    print(d["contracts"].head(40).to_string())
    print(p.tail(3).T.head(12))
