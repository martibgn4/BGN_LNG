"""EEX German and French power futures (base / peak; week, month, quarter, year) for the morning brief's Power Mix
section (D-080). Licensed Bloomberg data; it lives only in the git-ignored store:

* ``data/live/side/power_forward_contracts.parquet``: every candidate ticker with its reference check and ``resolved``;
* ``data/live/side/power_forwards.parquet``: daily settles of the resolved contracts, long format.

Contracts are specific (never generic tickers). Roots, windows and the PIT rule are in ``configs/sources/eex_power.yaml``.
Every function that talks to Bloomberg takes the ``bdp`` / ``bdh`` callables as arguments, so the logic is testable
offline and nothing here calls a vendor on import.
"""
from __future__ import annotations

import contextlib
import dataclasses
from datetime import date
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from ttf_forecaster.settings import load_config

MONTH_CODES = "FGHJKMNQUVXZ"
SIDE_FILE = "power_forwards.parquet"
CONTRACTS_FILE = "power_forward_contracts.parquet"
REF_FIELDS = ["NAME", "LAST_TRADEABLE_DT", "FUT_CONT_SIZE", "FUT_EXCH_NAME_LONG"]
COLUMNS = ["product", "tenor", "period", "delivery_start", "delivery_end", "ticker", "last_trade_date", "trade_date",
           "settle", "publication_time", "ingestion_time"]


def source_config(config_dir: str | None = None) -> dict[str, Any]:
    src = load_config("sources/eex_power", config_dir)
    if src.get("status") != "known":
        raise RuntimeError(f"configs/sources/eex_power.yaml: status {src.get('status')!r}, not known")
    return src


# ---------------------------------------------------------------------------------------------------------------
# Delivery periods and candidate tickers
# ---------------------------------------------------------------------------------------------------------------

def period_bounds(tenor: str, period: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    """[start, end) of a delivery period as naive local dates. ``period``: 2026-W48, 2026-12, 2027Q1 or 2027."""
    if tenor == "W":
        y, w = period.split("-W")
        start = pd.Timestamp(date.fromisocalendar(int(y), int(w), 1))
        return start, start + pd.Timedelta(days=7)
    p = pd.Period(period, freq={"M": "M", "Q": "Q", "Y": "Y"}[tenor])
    return p.start_time.normalize(), (p + 1).start_time.normalize()


def window_periods(tenor: str, today: pd.Timestamp, back: int, ahead: int) -> list[str]:
    today = pd.Timestamp(today).normalize()
    if tenor == "W":
        monday = today - pd.Timedelta(days=today.weekday())
        out = []
        for k in range(-back, ahead + 1):
            iso = (monday + pd.Timedelta(weeks=k)).isocalendar()
            out.append(f"{iso.year}-W{iso.week:02d}")
        return out
    freq = {"M": "M", "Q": "Q", "Y": "Y"}[tenor]
    p0 = today.to_period(freq)
    return [str(p0 + k) for k in range(-back, ahead + 1)]


def candidates(src: dict[str, Any], today: pd.Timestamp) -> pd.DataFrame:
    """Candidate tickers for every product, tenor and period in the window (two year forms for M/Q/Y)."""
    rows = []
    for prod, spec in src["products"].items():
        for tenor, win in src["window"].items():
            if (tenor == "W" and not spec.get("week_root")) or (tenor != "W" and tenor not in spec["roots"]):
                continue
            for per in window_periods(tenor, today, int(win["back"]), int(win["ahead"])):
                start, end = period_bounds(tenor, per)
                if tenor == "W":
                    y, w = per.split("-W")
                    forms = [f"{spec['week_root']}{int(w):02d}W{int(y) % 100:02d} Comdty"]
                else:
                    code = spec.get("month_code") or MONTH_CODES[start.month - 1]
                    forms = [f"{spec['roots'][tenor]}{code}{start.year % 100:02d} Comdty",
                             f"{spec['roots'][tenor]}{code}{start.year % 10} Comdty"]
                for k, t in enumerate(forms):
                    rows.append({"product": prod, "tenor": tenor, "period": per, "delivery_start": start,
                                 "delivery_end": end, "ticker": t, "form_rank": k})
    return pd.DataFrame(rows)


def resolve(cands: pd.DataFrame, ref: pd.DataFrame, src: dict[str, Any]) -> pd.DataFrame:
    """Join the reference check (index = ticker, lower-case field columns) and keep one ticker per contract: on EEX,
    at least ``min_contract_hours`` long, last trade in or shortly before delivery (rejects a 1-digit-year form that
    points at another decade)."""
    r = ref.copy()
    r.columns = [str(c).lower() for c in r.columns]
    out = cands.merge(r, left_on="ticker", right_index=True, how="left")
    for c in ("name", "last_tradeable_dt", "fut_cont_size", "fut_exch_name_long"):
        if c not in out:
            out[c] = np.nan
    ltd = pd.to_datetime(out["last_tradeable_dt"], errors="coerce")
    lead = np.where(out["tenor"] == "W", 10, 45)
    exch = out["product"].map(lambda p: (src["products"].get(p) or {}).get("exchange", src["exchange"]))
    ok = (out["name"].notna() & ltd.notna()
          & (ltd >= out["delivery_start"] - pd.to_timedelta(lead, unit="D")) & (ltd < out["delivery_end"])
          & (out["fut_exch_name_long"] == exch)
          & (pd.to_numeric(out["fut_cont_size"], errors="coerce") >= float(src["min_contract_hours"])))
    out = out.assign(last_trade_date=ltd, resolved=ok)
    out = out.sort_values(["product", "tenor", "period", "resolved", "form_rank"], ascending=[True, True, True, False, True])
    return out.drop_duplicates(["product", "tenor", "period"]).reset_index(drop=True)


# ---------------------------------------------------------------------------------------------------------------
# Settles
# ---------------------------------------------------------------------------------------------------------------

def publication_time(trade_date: pd.Series, src: dict[str, Any]) -> pd.Series:
    pub = src["publication"]
    hh, mm = (int(x) for x in str(pub["time"]).split(":"))
    local = pd.to_datetime(trade_date).dt.normalize() + pd.Timedelta(hours=hh, minutes=mm)
    return local.dt.tz_localize(pub["tz"]).dt.tz_convert("UTC")


def tidy(px: pd.DataFrame, contracts: pd.DataFrame, src: dict[str, Any], now: pd.Timestamp) -> pd.DataFrame:
    """``px``: long (date, ticker, settle). Adds contract details and the publication time; drops rows not yet public
    and non-positive settles (EEX power never settles at or below zero for a whole delivery period here)."""
    if px.empty:
        return pd.DataFrame(columns=COLUMNS)
    c = contracts.loc[contracts["resolved"], ["product", "tenor", "period", "delivery_start", "delivery_end", "ticker",
                                              "last_trade_date"]]
    d = px.rename(columns={"date": "trade_date"}).merge(c, on="ticker", how="inner")
    d["trade_date"] = pd.to_datetime(d["trade_date"]).dt.normalize()
    d["settle"] = pd.to_numeric(d["settle"], errors="coerce")
    d = d.dropna(subset=["settle"])
    d = d.loc[(d["settle"] > 0) & (d["trade_date"] <= d["last_trade_date"])]
    d["publication_time"] = publication_time(d["trade_date"], src)
    d["ingestion_time"] = pd.Timestamp(now)
    d = d.loc[d["publication_time"] <= pd.Timestamp(now)]
    return d[COLUMNS].sort_values(["product", "tenor", "period", "trade_date"]).reset_index(drop=True)


def merge_keep_existing(stored: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    """Stored (ticker, trade_date) rows are kept; only new days are added (same rule as the market-data refresh)."""
    if stored is None or stored.empty:
        return new.reset_index(drop=True)
    key = ["ticker", "trade_date"]
    fresh = new.merge(stored[key], on=key, how="left", indicator=True)
    fresh = fresh.loc[fresh["_merge"] == "left_only"].drop(columns="_merge")
    return pd.concat([stored, fresh], ignore_index=True).sort_values(["product", "tenor", "period", "trade_date"]) \
        .reset_index(drop=True)


def _bdh_long(bdh: Callable[..., pd.DataFrame], tickers: list[str], field: str, start: date, end: date,
              chunk: int = 40) -> pd.DataFrame:
    frames = []
    for i in range(0, len(tickers), chunk):
        w = bdh(tickers[i:i + chunk], [field], start.isoformat(), end.isoformat())
        if w is None or w.empty:
            continue
        w = w.copy()
        w.columns = [c[0] if isinstance(c, tuple) else c for c in w.columns]
        long = w.reset_index().melt(id_vars=w.index.name or "index", var_name="ticker", value_name="settle")
        frames.append(long.rename(columns={w.index.name or "index": "date"}).dropna(subset=["settle"]))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["date", "ticker", "settle"])


@contextlib.contextmanager
def patient_xbbg(timeout_ms: int = 5000, max_timeouts: int = 120):
    """xbbg 0.10.3 returns partial data, silently, after ~10 s of cumulative waits; lengthen them for the block."""
    try:
        from xbbg.core import pipeline as pl  # noqa: PLC0415
    except Exception:  # other xbbg versions: nothing to patch
        yield
        return
    names = [n for n in ("historical_pipeline_config", "reference_pipeline_config") if hasattr(pl, n)]
    orig = {n: getattr(pl, n) for n in names}
    try:
        for n, f in orig.items():
            setattr(pl, n, lambda f=f: dataclasses.replace(f(), timeout=timeout_ms, max_timeouts=max_timeouts))
        yield
    finally:
        for n, f in orig.items():
            setattr(pl, n, f)


def pull(bdp: Callable[..., pd.DataFrame], bdh: Callable[..., pd.DataFrame], root: Path,
         today: pd.Timestamp | None = None, src: dict[str, Any] | None = None) -> dict[str, Any]:
    """Resolve the window's contracts (only tickers not resolved before are reference-checked), then pull settles:
    ``history_days`` for a contract with nothing stored, else from ``lookback_days`` before its last stored settle."""
    src = src or source_config()
    now = pd.Timestamp.now(tz="UTC")
    today = pd.Timestamp(today or now.tz_convert(src["publication"]["tz"]).tz_localize(None)).normalize()
    side = Path(root) / "side"
    side.mkdir(parents=True, exist_ok=True)
    cpath = side / CONTRACTS_FILE
    known = pd.read_parquet(cpath) if cpath.exists() else pd.DataFrame()
    cands = candidates(src, today)
    done = set(known.loc[known["resolved"], "period"].astype(str) + "|" + known.loc[known["resolved"], "product"]) \
        if len(known) else set()
    todo = cands.loc[~(cands["period"] + "|" + cands["product"]).isin(done)]
    if len(todo):
        ref = bdp(sorted(todo["ticker"].unique()), REF_FIELDS)
        res = resolve(todo, ref if ref is not None else pd.DataFrame(), src)
        known = pd.concat([known.loc[known["resolved"]] if len(known) else known, res], ignore_index=True) \
            .drop_duplicates(["product", "tenor", "period"], keep="first")
        known.to_parquet(cpath, index=False)
    contracts = known.loc[known["resolved"]]
    spath = side / SIDE_FILE
    stored = pd.read_parquet(spath) if spath.exists() else pd.DataFrame(columns=COLUMNS)
    last = stored.groupby("ticker")["trade_date"].max() if len(stored) else pd.Series(dtype="datetime64[ns]")
    starts = {}
    for _, c in contracts.iterrows():
        t = c["ticker"]
        s = (last[t] - pd.Timedelta(days=int(src["lookback_days"]))) if t in last.index \
            else today - pd.Timedelta(days=int(src["history_days"]))
        if pd.Timestamp(c["last_trade_date"]) >= s:  # expired contracts with full history are not re-requested
            starts[t] = s.normalize()
    new = []
    for s, group in pd.Series(starts).groupby(lambda t: starts[t]):
        new.append(_bdh_long(bdh, list(group.index), src["field"], s.date(), today.date()))
    px = pd.concat(new, ignore_index=True) if new else pd.DataFrame(columns=["date", "ticker", "settle"])
    rows = tidy(px, known, src, now)
    out = merge_keep_existing(stored, rows)
    out.to_parquet(spath, index=False)
    return {"contracts_resolved": int(contracts["ticker"].nunique()), "checked_now": int(todo["ticker"].nunique()),
            "unresolved": sorted(set(cands["period"] + " " + cands["product"]) - set(contracts["period"] + " " + contracts["product"]))[:12],
            "tickers_requested": len(starts), "rows_pulled": len(rows), "rows_added": len(out) - len(stored),
            "last_trade_date": str(out["trade_date"].max().date()) if len(out) else None}


def load(root: Path, as_of: pd.Timestamp | None = None) -> pd.DataFrame:
    """Stored settles visible at ``as_of`` (publication time), or an empty frame."""
    path = Path(root) / "side" / SIDE_FILE
    if not path.exists():
        return pd.DataFrame(columns=COLUMNS)
    d = pd.read_parquet(path)
    if as_of is not None and len(d):
        d = d.loc[d["publication_time"] <= pd.Timestamp(as_of)]
    return d.reset_index(drop=True)
