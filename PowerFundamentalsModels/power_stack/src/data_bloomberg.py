"""Bloomberg loader (Desktop API via xbbg 0.10.3, Terminal on localhost:8194).

Roots below were found with //blp/instruments (src/bbg_search.py) on 2026-11-17. Individual contract
tickers are built as <root><month code><year> and each one is CONFIRMED with a reference request
(NAME, SECURITY_DES, LAST_TRADEABLE_DT) before history is pulled; unresolved tickers are dropped and
reported, never filled. Expired contracts use a 2-digit year (FPAV25), live ones 1-digit (FPAZ6), as
Bloomberg's own search results show; both forms are tried and the one that resolves is kept.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from xbbg import blp

from .units import BERLIN, local_hour_to_utc

RAW = Path(__file__).resolve().parents[1] / "data" / "raw" / "bloomberg"
MONTH_CODES = "FGHJKMNQUVXZ"
START = "2023-01-01"

# name -> (root, kind, unit, description from //blp/instruments)
FUTURES = {
    # EEX (Bloomberg exchange code EEE, FUT_EXCH_NAME_LONG 'European Energy Exchange'). The similarly
    # named FPA/FPR/FPY, FWC/FWD/FWE, FWT, KGW roots are ICE Endex (EDX) copies with little open
    # interest (FWCF7 OI 19 on 2026-11-17) and are NOT used.
    "de_base_m": ("DET", "M", "EUR/MWh", "Phelix DE Base Month Future (EEE)"),
    "de_base_q": ("JXT", "Q", "EUR/MWh", "Phelix DE Base Quarter Future (EEE)"),
    "de_base_y": ("JXY", "Y", "EUR/MWh", "Phelix DE Base Year Future (EEE)"),
    "de_peak_m": ("KLE", "M", "EUR/MWh", "Phelix DE Peak Month Future (EEE)"),
    "de_peak_q": ("KQE", "Q", "EUR/MWh", "Phelix DE Peak Quarter Future (EEE)"),
    "de_peak_y": ("KYE", "Y", "EUR/MWh", "Phelix DE Peak Year Future (EEE)"),
    "fr_base_m": ("FAC", "M", "EUR/MWh", "Baseload, French Monthly Financial (EEE)"),
    "fr_base_q": ("FAB", "Q", "EUR/MWh", "Baseload, French Quarterly Financial (EEE)"),
    "fr_base_y": ("FAA", "Y", "EUR/MWh", "Baseload, French Yearly Financial (EEE)"),
    "fr_peak_m": ("FIC", "M", "EUR/MWh", "Peakload, French Monthly Financial (EEE)"),
    "fr_peak_q": ("FIB", "Q", "EUR/MWh", "Peakload, French Quarterly Financial (EEE)"),
    "fr_peak_y": ("FIA", "Y", "EUR/MWh", "Peakload, French Yearly Financial (EEE)"),
    "ttf_m": ("TZT", "M", "EUR/MWh", "TTF Natural Gas Base Load Monthly Futures (EDX)"),
    "ttf_y": ("QTT", "Y", "EUR/MWh", "TTF Natural Gas Base Load Yearly Futures (EDX)"),
    "api2_m": ("XA", "M", "USD/t", "Coal, Rotterdam Monthly (ICE)"),
    "api2_y": ("TM", "Y", "USD/t", "Coal, Rotterdam Cal Year (ICE)"),
    "eua_dec": ("MO", "DEC", "EUR/t", "Emissions - EUA (EDX), December contracts"),
}
# Delivery periods needed so that every M+1..M+3, Q+1..Q+4, Cal+1..Cal+3 since 2023-01 is covered.
PERIODS = {"M": pd.period_range("2023-01", "2027-06", freq="M"),
           "Q": pd.period_range("2023Q1", "2027Q4", freq="Q"),
           "Y": pd.period_range("2023", "2029", freq="Y"),
           "DEC": pd.period_range("2023", "2029", freq="Y")}

WEEKLY = {"de_base_w": ("GER", "Phelix DE Base Weekly (EEE)"), "de_peak_w": ("GEP", "Phelix-DE Peak Week Future (EEE)"),
          "fr_base_w": ("FIB", "Baseload, French Week Financial (EEE)"),
          "fr_peak_w": ("FIP", "Peakload, French Week Financial (EEE)")}

SPOT = {  # name -> (ticker, field, unit, description)
    "ttf_da_egsi": ("EGSITFAD Index", "PX_LAST", "EUR/MWh", "EEX TTF EGSI spot index (weekday+weekend)"),
    "ttf_da_pegas": ("EEDATTF1 Index", "PX_LAST", "EUR/MWh", "PEGAS TTF Spot Day-Ahead"),
    "eurusd": ("EUR Curncy", "PX_LAST", "USD per EUR", "Euro Spot"),
    "de_da_base": ("LPXBHRBS Index", "PX_LAST", "EUR/MWh", "Epex Spot Germany Day-Ahead Auction Baseload Index"),
    "de_da_peak": ("LPXBHRPK Index", "PX_LAST", "EUR/MWh", "Epex Spot Germany Day-Ahead Auction Daily Peakload Index"),
}


def _codes(kind: str, p: pd.Period) -> str:
    if kind == "M":
        return MONTH_CODES[p.month - 1]
    if kind == "Q":
        return MONTH_CODES[(p.quarter - 1) * 3]
    if kind in ("Y",):
        return "F"
    if kind == "DEC":
        return "Z"
    raise ValueError(kind)


def candidates(root: str, kind: str) -> pd.DataFrame:
    rows = []
    for p in PERIODS[kind]:
        c = _codes(kind, p)
        yy, y = f"{p.year % 100:02d}", str(p.year % 10)
        # MO (EUA) uses 2-digit years even for live contracts (MOZ26, per //blp/instruments)
        forms = [f"{root}{c}{yy} Comdty", f"{root}{c}{y} Comdty"]
        for f in forms:
            rows.append({"root": root, "kind": kind, "period": str(p), "ticker": f})
    return pd.DataFrame(rows)


def resolve(cands: pd.DataFrame, cache: str, refresh: bool = False) -> pd.DataFrame:
    """Reference-check candidate tickers; keep one ticker per period whose LAST_TRADEABLE_DT is in
    or just before the delivery period (rejects a 1-digit-year form pointing at a different decade)."""
    path = RAW / f"resolve_{cache}.csv"
    if path.exists() and not refresh:
        return pd.read_csv(path)
    ref = blp.bdp(cands.ticker.tolist(), ["NAME", "SECURITY_DES", "CRNCY", "LAST_TRADEABLE_DT", "FUT_CONT_SIZE"])
    ref.index.name = "ticker"
    out = cands.merge(ref.reset_index(), on="ticker", how="left")
    out["last_tradeable_dt"] = pd.to_datetime(out.get("last_tradeable_dt"), errors="coerce")
    per = out.period.map(lambda s: pd.Period(s))
    start = per.map(lambda p: p.start_time)
    ok = out.last_tradeable_dt.notna() & (out.last_tradeable_dt >= start - pd.Timedelta(days=45)) & \
        (out.last_tradeable_dt <= per.map(lambda p: p.end_time))
    out["resolved"] = ok
    out = out.sort_values(["period", "resolved"], ascending=[True, False]).drop_duplicates("period")
    RAW.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    return out


def bdh_long(tickers: list[str], fields: list[str], start: str, end: str | None = None) -> pd.DataFrame:
    end = end or pd.Timestamp.today().strftime("%Y-%m-%d")
    frames = []
    for i in range(0, len(tickers), 50):
        d = blp.bdh(tickers[i:i + 50], fields, start, end)
        if d is None or d.empty:
            continue
        d = d.stack(level=0, future_stack=True).reset_index()
        d.columns = ["date", "ticker"] + [str(c).lower() for c in d.columns[2:]]
        frames.append(d)
    if not frames:
        return pd.DataFrame(columns=["date", "ticker"] + [f.lower() for f in fields])
    df = pd.concat(frames, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"])
    return df.dropna(subset=[c for c in df.columns if c not in ("date", "ticker")], how="all")


def pull_futures(refresh: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Daily settlements of every specific contract. Returns (long prices, resolution table)."""
    path = RAW / "futures_settlements.parquet"
    res_all = []
    for name, (root, kind, unit, desc) in FUTURES.items():
        r = resolve(candidates(root, kind), f"{name}", refresh)
        r["series"], r["unit"] = name, unit
        res_all.append(r)
    res = pd.concat(res_all, ignore_index=True)
    res.to_csv(RAW / "futures_contracts.csv", index=False)
    if path.exists() and not refresh:
        return pd.read_parquet(path), res
    tick = res.loc[res.resolved, "ticker"].tolist()
    px = bdh_long(tick, ["PX_SETTLE", "PX_LAST", "OPEN_INT"], START)
    px = px.merge(res[["ticker", "series", "period", "unit"]], on="ticker", how="left")
    px.to_parquet(path)
    return px, res


def pull_weekly(refresh: bool = False) -> pd.DataFrame:
    """Front-week futures: every weekly contract GERwwWyy / GEPwwWyy since 2023 (ISO weeks)."""
    path = RAW / "weekly_settlements.parquet"
    if path.exists() and not refresh:
        return pd.read_parquet(path)
    weeks = pd.date_range("2023-01-02", pd.Timestamp.today() + pd.Timedelta(days=21), freq="W-MON")
    rows = []
    for name, (root, desc) in WEEKLY.items():
        for w in weeks:
            iso = w.isocalendar()
            rows.append({"series": name, "week_start": w, "ticker": f"{root}{iso.week:02d}W{iso.year % 100:02d} Comdty"})
    c = pd.DataFrame(rows)
    ref = blp.bdp(c.ticker.tolist(), ["NAME", "LAST_TRADEABLE_DT"])
    ref.index.name = "ticker"
    c = c.merge(ref.reset_index(), on="ticker", how="left")
    c.to_csv(RAW / "weekly_contracts.csv", index=False)
    tick = c.loc[c.get("name").notna(), "ticker"].tolist()
    px = bdh_long(tick, ["PX_SETTLE", "PX_LAST"], START)
    px = px.merge(c[["ticker", "series", "week_start"]], on="ticker", how="left")
    px.to_parquet(path)
    return px


def pull_spot(refresh: bool = False) -> pd.DataFrame:
    path = RAW / "spot_daily.parquet"
    if path.exists() and not refresh:
        return pd.read_parquet(path)
    out = {}
    for name, (t, f, unit, desc) in SPOT.items():
        d = blp.bdh(t, f, START, pd.Timestamp.today().strftime("%Y-%m-%d"))
        out[name] = d.iloc[:, 0] if not d.empty else pd.Series(dtype=float)
    df = pd.DataFrame(out)
    df.index = pd.to_datetime(df.index)
    df.index.name = "date"
    df.to_parquet(path)
    return df


def _hourly_from_daily_tickers(wide: pd.DataFrame, n_regular: int, per_hour: int, extra: dict[str, int],
                               regular: list[str]) -> pd.Series:
    """Map daily-dated per-interval index tickers to UTC delivery starts.

    regular[k] is interval k (local wall-clock order, 00:00 first). extra[j] is the repeated interval j of
    the 02:00-03:00 hour on the autumn DST day.
    extra maps ticker -> slot within the repeated (second, CET) 02:00-03:00 hour on the autumn DST day
    (0 = 02:00*, 3 = 02:45* for quarter-hours).

    The Bloomberg date is the AUCTION day (D-1), not the delivery day: checked 2026-11-17 against SMARD
    DE-LU hourly prices, unshifted 0.1% of hours agree, shifted +1 day 98.6% agree. So delivery = date + 1.
    """
    step = pd.Timedelta(minutes=60 // per_hour)
    recs = {}
    for day, row in wide.iterrows():
        day = pd.Timestamp(day) + pd.Timedelta(days=1)      # auction date -> delivery date
        for k, t in enumerate(regular):
            v = row.get(t)
            if pd.isna(v):
                continue
            h, q = divmod(k, per_hour)
            ts = local_hour_to_utc(day, h + 1, repeated=False)
            if ts is None:           # spring gap hour: Bloomberg should have no value; skip if it does
                continue
            recs[ts + q * step] = v
        for t, j in extra.items():
            v = row.get(t)
            if pd.isna(v):
                continue
            ts = local_hour_to_utc(day, 3, repeated=True)
            if ts is not None and ts != local_hour_to_utc(day, 3, repeated=False):
                recs[ts + j * step] = v
    s = pd.Series(recs, dtype="float64").sort_index()
    s.index.name = "utc_start"
    return s


def pull_de_da_hourly(refresh: bool = False) -> pd.Series:
    path = RAW / "de_da_hourly_bbg.parquet"
    if path.exists() and not refresh:
        return pd.read_parquet(path).iloc[:, 0]
    reg = [f"LPXBHR{h:02d} Index" for h in range(1, 25)]
    extra = {"LPXBHR25 Index": 0}          # "02:00*-03:00"
    w = blp.bdh(reg + list(extra), "PX_LAST", "2022-12-31", pd.Timestamp.today().strftime("%Y-%m-%d"))  # auction day of 2023-01-01
    w.columns = w.columns.get_level_values(0)
    w.to_parquet(RAW / "de_da_hourly_bbg_raw_wide.parquet")
    s = _hourly_from_daily_tickers(w, 24, 1, extra, reg)
    s.to_frame("price_de_lu_bbg").to_parquet(path)
    return s


def pull_de_da_qh(refresh: bool = False, start: str = "2025-09-29") -> pd.Series:
    path = RAW / "de_da_qh_bbg.parquet"
    if path.exists() and not refresh:
        return pd.read_parquet(path).iloc[:, 0]
    reg = [f"DEDAQH{k:02d} Index" for k in range(1, 97)]
    # Only the last repeated quarter-hour exists on Bloomberg ("DEDAQ100: 02:45*-03:00*"); //blp/instruments
    # returns no ticker for 02:00*, 02:15*, 02:30*. Those three slots stay missing (filled from nothing).
    extra = {"DEDAQ100 Index": 3}
    w = blp.bdh(reg + list(extra), "PX_LAST", start, pd.Timestamp.today().strftime("%Y-%m-%d"))
    w.columns = w.columns.get_level_values(0)
    w.to_parquet(RAW / "de_da_qh_bbg_raw_wide.parquet")
    s = _hourly_from_daily_tickers(w, 96, 4, extra, reg)
    s.to_frame("price_de_lu_qh_bbg").to_parquet(path)
    return s


FLOW_BORDERS = {"AT": "BF1C16AV", "CH": "BF1C18AV", "CZ": "BF1C19AV", "DK": "BF1C20AV", "NL": "BF1C22AV",
                "PL": "BF1C24AV", "SE": "BF1C25AV", "FR": "BF1C70AV", "BE": "BF1C90AV", "NO": "BF1C92AV"}
# Luxembourg has only the NT (non-averaged) ticker BF1C23NT; DE-LU is one bidding zone, so it is not a border.


def pull_flows_daily(refresh: bool = False) -> pd.DataFrame:
    """Daily-average net physical flow Germany -> neighbour (MW, positive = export from DE)."""
    path = RAW / "flows_net_daily_bbg.parquet"
    if path.exists() and not refresh:
        return pd.read_parquet(path)
    tick = {f"{v} Index": k for k, v in FLOW_BORDERS.items()}
    d = blp.bdh(list(tick), "PX_LAST", START, pd.Timestamp.today().strftime("%Y-%m-%d"))
    d.columns = [tick[c] for c in d.columns.get_level_values(0)]
    d.index = pd.to_datetime(d.index)
    d.index.name = "date"
    d.to_parquet(path)
    return d


def pull_outages_de(refresh: bool = False) -> pd.DataFrame:
    """Unavailable MW by fuel for DE (BSRCH ASSET_OUTAGE:POWER_PLANT). Rolling 1-year history only."""
    path = RAW / "outages_de_bsrch.parquet"
    if path.exists() and not refresh:
        return pd.read_parquet(path)
    today = pd.Timestamp.today().normalize()
    d = blp.bsrch("ASSET_OUTAGE:POWER_PLANT", {"LOCATION": "DE",
                  # must lie inside the rolling 1-year window, or BSRCH returns an empty frame
                  "START_DATE": (today - pd.DateOffset(years=1) + pd.Timedelta(days=1)).strftime("%Y%m%d"),
                  "END_DATE": (today + pd.DateOffset(years=2)).strftime("%Y%m%d"),
                  "AS_OF_DATE": today.strftime("%Y%m%d"), "STACK": "FALSE"})
    d.to_parquet(path)
    return d


EXTRA_FUTURES = {"gasoil_m": ("QS", "M", "USD/t", "Low Sulphur Gasoil Futures (ICE)")}


def pull_extra_futures(refresh: bool = False) -> pd.DataFrame:
    """Fuel for the oil peakers (not in the brief's list; added 2026-11-18). Same resolve rules."""
    path = RAW / "extra_futures_settlements.parquet"
    if path.exists() and not refresh:
        return pd.read_parquet(path)
    res = []
    for name, (root, kind, unit, desc) in EXTRA_FUTURES.items():
        r = resolve(candidates(root, kind), name, refresh)
        r["series"], r["unit"] = name, unit
        res.append(r)
    res = pd.concat(res, ignore_index=True)
    res.to_csv(RAW / "extra_futures_contracts.csv", index=False)
    px = bdh_long(res.loc[res.resolved, "ticker"].tolist(), ["PX_SETTLE", "PX_LAST"], START)
    px = px.merge(res[["ticker", "series", "period", "unit"]], on="ticker", how="left")
    px.to_parquet(path)
    return px


def extend_futures(names: list[str], last_period: str) -> pd.DataFrame:
    """Add contracts beyond PERIODS (e.g. monthly to 2027-12) to the cached settlements, same resolve
    rules. Appends to futures_settlements.parquet and futures_contracts.csv."""
    path = RAW / "futures_settlements.parquet"
    px_old = pd.read_parquet(path)
    res_old = pd.read_csv(RAW / "futures_contracts.csv")
    new_res = []
    for name in names:
        root, kind, unit, desc = FUTURES[name]
        have = set(res_old[res_old.series == name].period.astype(str))
        freq = {"M": "M", "Q": "Q", "Y": "Y", "DEC": "Y"}[kind]
        per = pd.period_range(PERIODS[kind][0], last_period, freq=freq)
        per = [p for p in per if str(p) not in have]
        if not per:
            continue
        saved = PERIODS[kind]
        PERIODS[kind] = pd.PeriodIndex(per)
        try:
            r = resolve(candidates(root, kind), f"{name}_ext_{last_period}", refresh=True)
        finally:
            PERIODS[kind] = saved
        r["series"], r["unit"] = name, unit
        new_res.append(r)
    if not new_res:
        return px_old
    new_res = pd.concat(new_res, ignore_index=True)
    tick = new_res.loc[new_res.resolved, "ticker"].tolist()
    px = bdh_long(tick, ["PX_SETTLE", "PX_LAST", "OPEN_INT"], START)
    px = px.merge(new_res[["ticker", "series", "period", "unit"]], on="ticker", how="left")
    pd.concat([px_old, px], ignore_index=True).to_parquet(path)
    pd.concat([res_old, new_res], ignore_index=True).to_csv(RAW / "futures_contracts.csv", index=False)
    return px


def update_recent(since: str) -> pd.DataFrame:
    """Re-pull settlements since `since` for every resolved contract in futures_contracts.csv and
    replace the overlapping rows (picks up the latest settlement day)."""
    path = RAW / "futures_settlements.parquet"
    old = pd.read_parquet(path)
    res = pd.read_csv(RAW / "futures_contracts.csv")
    res = res[res.resolved.astype(bool)]
    px = bdh_long(res.ticker.tolist(), ["PX_SETTLE", "PX_LAST", "OPEN_INT"], since)
    px = px.merge(res[["ticker", "series", "period", "unit"]], on="ticker", how="left")
    keep = old[old.date < pd.Timestamp(since)]
    new = pd.concat([keep, px], ignore_index=True)
    new.to_parquet(path)
    return px
