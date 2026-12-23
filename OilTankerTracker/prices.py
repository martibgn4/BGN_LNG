"""Crude prices, grade differentials, OSPs, freight and arbitrage indicators.

Everything comes from Bloomberg tickers in config.PRICE_TICKERS (only ones this
login is entitled to; see the note there). The daily history is stored in
PRICES_FILE and topped up each run, so the report never depends on one pull.

The arbitrage numbers are indicative, $/bbl, from daily closes:
* freight is the Baltic spot FFA in $/t divided by the route's bbl/t;
* "landed" = FOB price + freight; no insurance, losses, port costs or quality
  adjustment, and the FOB and freight dates are the same day.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from OilTankerTracker import config as C

log = logging.getLogger(__name__)


# --- Pull and store -----------------------------------------------------------------

def pull(start: str | None = None, end: str | None = None, keys=None) -> pd.DataFrame:
    """Wide frame (date x key) of PX_LAST from Bloomberg."""
    from xbbg import blp
    import warnings

    keys = list(keys or C.PRICE_TICKERS)
    tick = {C.PRICE_TICKERS[k][0]: k for k in keys}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        h = blp.bdh(list(tick), "PX_LAST", start or C.PRICE_HISTORY_START,
                    end or pd.Timestamp.today().strftime("%Y-%m-%d"))
    if h is None or h.empty:
        return pd.DataFrame()
    h.columns = [tick[c[0]] for c in h.columns]
    h.index = pd.to_datetime(h.index)
    return h.sort_index()


def update(lookback_days: int = 45) -> dict:
    """Top up PRICES_FILE: full history the first time (or for a new key), else
    the last ``lookback_days`` (late revisions and monthly OSPs are re-read)."""
    stored = load()
    new_keys = [k for k in C.PRICE_TICKERS if k not in stored.columns]
    frames = []
    if new_keys:
        frames.append(pull(keys=new_keys))
    old_keys = [k for k in C.PRICE_TICKERS if k in stored.columns]
    if old_keys:
        start = (pd.Timestamp.today() - pd.Timedelta(days=lookback_days)).strftime("%Y-%m-%d")
        frames.append(pull(start=start, keys=old_keys))
    got = pd.concat([f for f in frames if len(f)], axis=1) if any(len(f) for f in frames) else pd.DataFrame()
    if got.empty:
        log.warning("price pull came back empty")
        return {"rows": 0}
    out = got.combine_first(stored) if len(stored) else got
    out = out[sorted(out.columns)]
    C.OUT_DIR.mkdir(parents=True, exist_ok=True)
    out.to_parquet(C.PRICES_FILE)
    empty = [k for k in C.PRICE_TICKERS if k not in out or out[k].dropna().empty]
    if empty:
        log.warning("no data for %s", empty)
    return {"rows": len(out), "last": str(out.index.max().date()), "new_keys": new_keys, "empty": empty}


def load() -> pd.DataFrame:
    return pd.read_parquet(C.PRICES_FILE) if C.PRICES_FILE.exists() else pd.DataFrame()


# --- Derived series -----------------------------------------------------------------

def derived(px: pd.DataFrame) -> pd.DataFrame:
    """Daily series used by the tables, all $/bbl. Missing inputs give NaN."""
    p = px.copy()
    g = lambda k: p[k] if k in p else pd.Series(np.nan, index=p.index)  # noqa: E731
    d = pd.DataFrame(index=p.index)
    d["wti_meh"] = g("wti_m1") + g("wti_meh_diff")
    d["mars"] = g("wti_m1") + g("mars_wti")
    for r, f in C.FREIGHT_BBL_PER_T.items():
        d[f"{r}_bbl"] = g(r) / f
    # US Gulf -> Europe: Dated Brent minus WTI Houston landed by TD25 (>0 = arb open)
    d["arb_us_europe"] = g("dated") - (d["wti_meh"] + d["td25_bbl"])
    # US Gulf -> China vs Gulf grades landed by TD3C (>0 = WTI landed cheaper)
    d["arb_us_asia_vs_dubai"] = (g("dubai") + d["td3c_bbl"]) - (d["wti_meh"] + d["td22_bbl"])
    d["arb_us_asia_vs_murban"] = (g("murban") + d["td3c_bbl"]) - (d["wti_meh"] + d["td22_bbl"])
    d["murban_dubai"] = g("murban") - g("dubai")
    d["dubai_dated"] = g("dubai") - g("dated")
    return d


def _monthly_last(s: pd.Series) -> pd.Series:
    return s.dropna().groupby(s.dropna().index.to_period("M")).last()


def _changes(s: pd.Series, asof: pd.Timestamp) -> dict:
    s = s.dropna()
    s = s[s.index <= asof]
    if s.empty:
        return {}

    def at(days):
        prev = s[s.index <= s.index[-1] - pd.Timedelta(days=days)]
        return s.iloc[-1] - prev.iloc[-1] if len(prev) else np.nan

    yr = s[s.index > s.index[-1] - pd.Timedelta(days=365)]
    pct = (yr < s.iloc[-1]).mean() * 100 if len(yr) > 20 else np.nan
    return {"Last": s.iloc[-1], "Date": s.index[-1], "1d": at(1), "1w": at(7), "1m": at(30),
            "1y pctile": pct}


def board(px: pd.DataFrame, asof: pd.Timestamp | None = None) -> pd.DataFrame:
    """Benchmarks and spreads: last, changes, where the level sits in its last year."""
    asof = asof or px.index.max()
    d = derived(px)
    rows = []
    items = [("dated", "Dated Brent"), ("brent_m1", "ICE Brent M1"), ("wti_m1", "NYMEX WTI M1"),
             ("dubai", "Dubai"), ("oman", "Oman"), ("murban", "Murban (cargo)"),
             ("wti_midland", "WTI Midland"), ("wti_meh", "WTI Houston (MEH)"), ("lls", "LLS"),
             ("mars", "Mars"), ("efs", "Brent-Dubai EFS M1"), ("dfl", "Dated vs front-line Brent"),
             ("wti_brent", "WTI - Brent M1"), ("murban_dubai", "Murban - Dubai"),
             ("dubai_dated", "Dubai - Dated")]
    both = px.join(d, how="outer")
    for k, label in items:
        if k in both and both[k].notna().any():
            rows.append({"Benchmark / spread ($/bbl)": label, **_changes(both[k], asof)})
    return pd.DataFrame(rows)


BENCH_LABEL = {"dated": "Dated", "dubai": "Dubai", "oman_dubai": "Oman/Dubai", "oman": "Oman"}


def price_basis(px: pd.DataFrame, key: str, window: int = 60, max_levels: int = 6) -> tuple[str, str]:
    """(benchmark key, "formula" or "market"). Several Bloomberg Gulf "cargo" prices are
    a benchmark plus the monthly OSP: against that benchmark the differential takes only
    a handful of values. Checked against Oman/Dubai, Dubai and Oman."""
    if key in {"wti_midland", "lls", "mars", "wti_meh"}:
        return "dated", "market"
    for b in ("oman_dubai", "dubai", "oman"):
        if b != key and b in px and key in px:
            d = (px[key] - px[b]).dropna().round(2).tail(window)
            if len(d) >= 20 and d.nunique() <= max_levels:
                return b, "formula"
    return "dubai", "market"


def grade_diffs(px: pd.DataFrame, asof: pd.Timestamp | None = None) -> pd.DataFrame:
    """Each grade's price vs its benchmark ($/bbl), with whether Bloomberg's price is a
    market assessment or a formula (benchmark + monthly OSP: moves only once a month)."""
    asof = asof or px.index.max()
    both = px.join(derived(px)[["wti_meh", "mars"]], how="left")
    keys = [k for k, (_, _, kind) in C.PRICE_TICKERS.items()
            if kind == "outright" and k not in {"dated", "brent_m1", "wti_m1", "dubai", "oman_dubai", "murban_fut"}]
    rows = []
    for k in keys + ["wti_meh", "mars"]:
        if k not in both or both[k].dropna().empty:
            continue
        bench, basis = price_basis(both, k)
        ch = _changes(both[k] - both[bench], asof)
        if not ch:
            continue
        label = {"wti_meh": "WTI Houston (MEH)", "mars": "Mars"}.get(k) or C.PRICE_TICKERS[k][1]
        rows.append({"Grade": label, "vs": BENCH_LABEL[bench], "Basis": basis,
                     "Price": both[k].dropna().iloc[-1], "Diff": ch["Last"], "1w": ch["1w"], "1m": ch["1m"],
                     "1y pctile": ch["1y pctile"], "Date": ch["Date"]})
    out = pd.DataFrame(rows)
    return out.sort_values(["Basis", "vs", "Diff"], ascending=[False, True, False]) if len(out) else out


def osp_table(px: pd.DataFrame) -> pd.DataFrame:
    """Latest monthly OSP differential, the month before, and the change."""
    rows = []
    for k, (tk, label, kind) in C.PRICE_TICKERS.items():
        if kind != "osp" or k not in px:
            continue
        m = _monthly_last(px[k])
        if m.empty:
            continue
        prev = m.iloc[-2] if len(m) > 1 else np.nan
        rows.append({"OSP ($/bbl differential)": label, "Month": str(m.index[-1]), "OSP": m.iloc[-1],
                     "Previous": prev, "Change": m.iloc[-1] - prev,
                     "12m low": m.iloc[-12:].min(), "12m high": m.iloc[-12:].max()})
    return pd.DataFrame(rows)


def freight_table(px: pd.DataFrame, asof: pd.Timestamp | None = None) -> pd.DataFrame:
    asof = asof or px.index.max()
    rows = []
    for r, f in C.FREIGHT_BBL_PER_T.items():
        if r not in px or px[r].dropna().empty:
            continue
        ch = _changes(px[r], asof)
        rows.append({"Route": C.PRICE_TICKERS[r][1], "$/t": ch["Last"], "$/bbl": ch["Last"] / f,
                     "1w $/t": ch["1w"], "1m $/t": ch["1m"], "1y pctile": ch["1y pctile"], "Date": ch["Date"]})
    return pd.DataFrame(rows)


def landed_china(px: pd.DataFrame) -> pd.DataFrame:
    """Indicative cost landed in China ($/bbl): Gulf/Asia grades by TD3C, WTI by TD22.
    Arab Light uses its Asia OSP on the Oman/Dubai average. Cheapest first."""
    last = px.ffill().iloc[-1]
    td3c = last.get("td3c", np.nan) / C.FREIGHT_BBL_PER_T["td3c"]
    td22 = last.get("td22", np.nan) / C.FREIGHT_BBL_PER_T["td22"]
    wti_meh = last.get("wti_m1", np.nan) + last.get("wti_meh_diff", np.nan)
    rows = [("WTI Houston (via TD22)", "market", wti_meh, td22)]
    for k in ("dubai", "oman", "murban", "upper_zakum", "qatar_marine", "kuwait", "basrah_heavy", "iran_light"):
        if k in last and pd.notna(last[k]):
            basis = "benchmark" if k in ("dubai", "oman") else price_basis(px, k)[1]
            rows.append((C.PRICE_TICKERS[k][1] + " (via TD3C)", basis, last[k], td3c))
    if pd.notna(last.get("osp_al_asia")) and pd.notna(last.get("oman_dubai")):
        rows.append(("Arab Light (via TD3C)", "formula", last["oman_dubai"] + last["osp_al_asia"], td3c))
    df = pd.DataFrame(rows, columns=["Crude", "Basis", "FOB", "Freight"])
    df["Landed"] = df["FOB"] + df["Freight"]
    df["vs Dubai landed"] = df["Landed"] - (last.get("dubai", np.nan) + td3c)
    return df.sort_values("Landed").reset_index(drop=True)


ARBS = {
    "arb_us_europe": "US Gulf to Europe: Dated - (WTI MEH + TD25)",
    "arb_us_asia_vs_dubai": "US Gulf to China vs Dubai: (Dubai + TD3C) - (WTI MEH + TD22)",
    "arb_us_asia_vs_murban": "US Gulf to China vs Murban: (Murban + TD3C) - (WTI MEH + TD22)",
}


def arb_table(px: pd.DataFrame, asof: pd.Timestamp | None = None) -> pd.DataFrame:
    asof = asof or px.index.max()
    d = derived(px)
    rows = []
    for k, label in ARBS.items():
        ch = _changes(d[k], asof)
        if ch:
            rows.append({"Arbitrage (>0 = open, $/bbl)": label, **ch})
    return pd.DataFrame(rows)


# --- Prices against flows -------------------------------------------------------------

EAST = {"East", "China", "Japan", "South East Asia", "India", "Korea"}
EUROPE = {"UKC", "West Mediterranean", "Baltic Sea"}


def weekly_arbs_vs_fixtures(px: pd.DataFrame, fix: pd.DataFrame, weeks: int = 12) -> pd.DataFrame:
    """Per fixture week (Mon): average arbs and EFS, and the fixtures they should move."""
    d = derived(px).join(px[["efs"]] if "efs" in px else pd.DataFrame(index=px.index))
    wk = lambda idx: idx - pd.to_timedelta(idx.weekday, unit="D")  # noqa: E731
    d["week"] = wk(d.index.normalize())
    a = d.groupby("week")[["arb_us_europe", "arb_us_asia_vs_dubai", "efs"]].mean()
    if fix is None or fix.empty:
        return pd.DataFrame()
    f = fix.copy()
    f["week"] = wk(pd.DatetimeIndex(f["fixture_date"])).values
    usac = f["origin"].isin(["USAC"])
    cnt = pd.DataFrame({
        "US to Europe": f[usac & f["destination"].isin(EUROPE)].groupby("week").size(),
        "US to East": f[usac & f["destination"].isin(EAST)].groupby("week").size(),
        "WAF to East": f[(f["origin"] == "West Africa") & f["destination"].isin(EAST)].groupby("week").size(),
        "WAF to Europe": f[(f["origin"] == "West Africa") & f["destination"].isin(EUROPE)].groupby("week").size(),
        "AG to East": f[(f["origin"] == "Arabian Gulf") & f["destination"].isin(EAST)].groupby("week").size(),
        "All": f.groupby("week").size(),
    })
    out = a.join(cnt, how="outer")
    out = out[out.index >= f["week"].min()].tail(weeks)
    counts = list(cnt.columns)
    out[counts] = out[counts].fillna(0).astype(int)
    out = out.rename(columns={"arb_us_europe": "Arb US-Europe", "arb_us_asia_vs_dubai": "Arb US-China",
                              "efs": "EFS"})
    out.index = [f"w/c {w:%d-%b}" for w in out.index]
    return out.rename_axis("Fixture week").reset_index()
