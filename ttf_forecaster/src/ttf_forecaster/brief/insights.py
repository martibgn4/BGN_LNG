"""Rule-based headline insights for the brief: each rule reads the computed views and returns (score, tag, text).

Scores rank the headlines (bigger = more unusual / more price-relevant); they are heuristics, not forecasts. Every
sentence quotes the number it is based on so the reader can check it against the tables below.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

BULL, BEAR, INFO = "bullish", "bearish", "info"


def _f(x: float, nd: int = 1, signed: bool = True) -> str:
    if x is None or not np.isfinite(x):
        return "n/a"
    return f"{x:+.{nd}f}" if signed else f"{x:.{nd}f}"


def _row(df: pd.DataFrame, key: str, col: str = "series") -> pd.Series | None:
    r = df.loc[df[col] == key] if len(df) else df
    return r.iloc[0] if len(r) else None


def build(v: dict[str, Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []

    def add(score: float, tag: str, text: str, section: str) -> None:
        out.append({"score": float(score) if np.isfinite(score) else 0.0, "tag": tag, "text": text, "section": section})

    board = v["board"]
    ttf = _row(board, "TTF", "hub")
    if ttf is not None:
        add(abs(ttf["z_1w"]) + (1.5 if ttf["pct_1y"] > 95 or ttf["pct_1y"] < 5 else 0),
            BULL if ttf["chg_1w"] > 0 else BEAR,
            f"TTF {ttf['contract']} at {ttf['last']:.2f} EUR/MWh ({_f(ttf['chg_1w'], 2)} w/w, {ttf['z_1w']:+.1f}σ); "
            f"{ttf['pct_1y']:.0f}th percentile of the past year.", "prices")
    jkm = _row(board, "JKM", "hub")
    if jkm is not None and abs(jkm["z_1w"]) > 1.5:
        add(abs(jkm["z_1w"]), BULL if jkm["chg_1w"] > 0 else BEAR,
            f"JKM {jkm['contract']} moved {_f(jkm['chg_1w'], 2)} EUR/MWh w/w ({jkm['z_1w']:+.1f}σ), to {jkm['last']:.2f} EUR/MWh "
            f"({jkm['usd_mmbtu']:.2f} $/MMBtu).", "prices")

    sp = v["spread_table"]
    sw = sp.loc[sp["spread"].str.contains("Sum-")]
    if len(sw):
        r = sw.iloc[0]
        if r["last"] > 0:
            add(2.0 + max(0, (r["pct_1y"] - 80) / 10), BULL,
                f"Summer over winter: {r['spread']} = {_f(r['last'], 2)} EUR/MWh "
                f"({r['pct_1y']:.0f}th pct, 1y). Intrinsic storage value is negative, so the market is paying for next summer's refill.",
                "curve")
        else:
            add(0.5, INFO, f"{r['spread']} at {_f(r['last'], 2)}: normal contango, injection pays intrinsically.", "curve")

    arb = v["arb"]
    if len(arb):
        a0 = arb.iloc[0]
        flips = arb.loc[np.sign(arb["asia_minus_eu"]) != np.sign(a0["asia_minus_eu"]), "month"]
        where = "Asia" if a0["asia_minus_eu"] > 0 else "Europe"
        txt = (f"US cargo for {a0['month']:%b-%y}: {where} nets back {abs(a0['asia_minus_eu']):.2f} $/MMBtu more after freight "
               f"(NWE {a0['netback_eu']:.2f} vs N Asia {a0['netback_asia']:.2f}).")
        if len(flips):
            txt += f" The arb flips from {flips.iloc[0]:%b-%y}."
        add(1.0 + abs(a0["asia_minus_eu"]), BULL if where == "Asia" else INFO, txt, "arb")
        m = arb["us_margin"].min()
        if m < 0:
            bad = ", ".join(f"{x:%b-%y}" for x in arb.loc[arb["us_margin"] < 0, "month"])
            add(3.0, BULL, f"US cargo cancellation risk: netback below 115% HH in {bad}.", "arb")
        else:
            add(0.6, INFO, f"No US cancellation risk: the lowest forward margin over 115% HH is {m:.1f} $/MMBtu "
                f"(TTF-HH {sp.loc[sp['spread'].str.startswith('TTF-HH'), 'last'].iloc[0]:.1f}). US supply is capacity-bound, not price-bound.", "arb")

    st = v["storage"]
    dev = st["cur"] - st["avg5"]
    proj = st["proj"]
    pe = proj.iloc[-1] if len(proj) else pd.Series(dtype=float)
    add(abs(dev) / 3, BULL if dev < 0 else BEAR,
        f"EU storage {st['cur']:.1f}% full ({st['inv_twh']:.0f} TWh) on {st['date']:%d %b}: {_f(dev)} pp vs 5y avg, "
        f"{_f(st['cur'] - st['ly'])} pp vs last year.", "storage")
    if len(pe):
        add(abs(dev) / 4 + (2 if pe.min() < 20 else 0), BULL if pe.mean() < 30 else INFO,
            f"With each of the last 5 winters' withdrawals, EU storage ends {st['end']:%d %b} at "
            f"{pe.min():.0f}-{pe.max():.0f}% (mean {pe.mean():.0f}%).", "storage")
    if np.isfinite(st["net7"]) and np.isfinite(st["net7_5y"]):
        d = st["net7"] - st["net7_5y"]
        add(abs(d) / 400, BEAR if d > 0 else BULL,
            f"Net injection {st['net7']:.0f} GWh/d (7d) vs {st['net7_5y']:.0f} 5y avg for the date ({_f(d, 0)}).", "storage")

    sup = v["supply"]
    no = _row(sup, "Norway exits, total")
    if no is not None:
        add(abs(no["vs_ly_pct"]) / 5, BEAR if no["vs_last_year"] > 0 else BULL,
            f"Norway exits {no['avg_7d']:,.0f} GWh/d (7d), {_f(no['vs_ly_pct'], 0)}% y/y, {_f(no['vs_prior_30d'], 0)} GWh/d "
            "vs prior 30d.",
            "supply")
    go = v["gassco"]
    if len(go) and "planned" in go:
        add(go["planned"].mean() / 160, BULL,
            f"Gassco planned maintenance averages {go['planned'].mean():,.0f} GWh/d over the next {len(go)} days "
            f"(peak {go['planned'].max():,.0f} GWh/d on {go['planned'].idxmax():%d %b}).", "supply")
    so = _row(sup, "EU LNG send-out")
    if so is not None:
        add(abs(so["vs_ly_pct"]) / 6, BULL if so["vs_last_year"] < 0 else BEAR,
            f"EU LNG send-out {so['avg_7d']:.0f} GWh/d (7d), {_f(so['vs_ly_pct'], 0)}% y/y.", "supply")

    gl = pd.concat([v["global"], v["stocks"]], ignore_index=True)
    for lab, w in (("Qatar exports", 1.0), ("US exports", 0.6), ("North Asia imports", 0.5),
                   ("LNG afloat > 20 days (floating storage proxy)", 0.4)):
        r = _row(gl, lab)
        if r is not None and np.isfinite(r["vs_ly_pct"]) and abs(r["vs_ly_pct"]) > 10:
            bull = (r["vs_last_year"] < 0) if "exports" in lab else (r["vs_last_year"] > 0) if "imports" in lab else (r["vs_last_year"] < 0)
            add(w * abs(r["vs_ly_pct"]) / 10, BULL if bull else BEAR,
                f"{lab}: {r['avg_7d']:,.0f} {r['unit']} (7d), {_f(r['vs_ly_pct'], 0)}% y/y.", "global")
    imp = v["imports"]
    r = _row(imp, "NWE", "region")
    if r is not None and r["cargoes_30d_ly"] > 0:
        d = 100 * (r["cargoes_30d"] / r["cargoes_30d_ly"] - 1)
        add(abs(d) / 10, BULL if d < 0 else BEAR,
            f"NWE LNG arrivals: {r['cargoes_30d']:.0f} cargoes in 30 days vs {r['cargoes_30d_ly']:.0f} a year ago ({_f(d, 0)}%).", "lng")
    ar = v["arrivals"]
    r = ar.loc[ar["region"].str.startswith("Europe") & (ar["window"] == "14d")] if len(ar) else ar
    if len(r) and np.isfinite(r["cargoes_prev"].iloc[0]):
        d = r["cargoes_now"].iloc[0] - r["cargoes_prev"].iloc[0]
        add(abs(d) / 2, BULL if d < 0 else (BEAR if d > 0 else INFO),
            f"Laden vessels declaring a European port within 14 days: {r['cargoes_now'].iloc[0]:.0f} "
            f"({r['gwh_now'].iloc[0]:,.0f} GWh), {_f(d, 0)} cargoes vs the previous fleet snapshot.", "lng")

    hd = v["hdd_table"]
    r = _row(hd, v["region"].upper(), "area")
    if r is not None:
        add(abs(r["anom_wk1"]) / 4 + abs(r["revision_dod"]) / 3, BULL if r["anom_wk1"] + r["revision_dod"] > 0 else BEAR,
            f"{v['region'].upper()} weather: week-1 HDD {_f(r['anom_wk1'])} vs 10y normal, week 2 {_f(r['anom_wk2'])}; "
            f"day-on-day revision {_f(r['revision_dod'])} HDD (ECMWF ENS, {r['issue']}).", "weather")
    e = v["efor"]
    g, gp = e["gas"], e["gas_prev"].reindex(e["gas"].index)
    full = g.notna().all(axis=1) & gp.notna().all(axis=1)
    if full.any():
        rev = float((g.loc[full].sum(axis=1) - gp.loc[full].sum(axis=1)).sum())
        add(abs(rev) / 530, BULL if rev > 0 else BEAR,
            f"EFOR res/com gas demand ({'+'.join(g.columns)}): next-7d avg {g.iloc[:7].sum(axis=1).mean():,.0f} GWh/d; "
            f"revision vs previous run {_f(rev, 0)} GWh over {int(full.sum())} common days.", "weather")

    fs = v["switching"].dropna(subset=["TTF", "switch_price"])
    if len(fs):
        z = fs.iloc[-1]
        add(1.0, INFO if z["TTF"] > z["switch_price"] else BEAR,
            f"Fuel switching: TTF {z['TTF']:.1f} vs coal-switch price {z['switch_price']:.1f} EUR/MWh "
            f"(clean spark {z['clean_spark']:+.1f}, clean dark {z['clean_dark']:+.1f}). "
            + ("Coal is in merit ahead of gas; power-sector gas demand has little room to fall further." if z["TTF"] > z["switch_price"]
               else "Gas is in merit ahead of coal."), "power")

    fr = v["freight"]
    for _, r in fr.iterrows():
        if np.isfinite(r["vs_ly_pct"]) and abs(r["vs_ly_pct"]) > 25:
            add(abs(r["vs_ly_pct"]) / 40, INFO, f"{r['series']} {r['avg_7d']:.1f} k$/d, {_f(r['vs_ly_pct'], 0)}% y/y.", "freight")
            break

    vv, bv = v["vol"], v["state"]
    iv = vv["iv"].iloc[-1] if len(vv["iv"]) else np.nan
    add(1.2 if bv["state"] != "normal" else 0.6, INFO,
        f"Behaviour state: {bv['state'].upper()} for {bv['days_in_state']} sessions (p={bv['probs'].max():.2f}); "
        f"P(at least 3 hot sessions in the next 5) = {bv['p_hot_5']:.0%}. HAR 20d vol {100 * vv['har']:.0f}% vs implied {iv:.0f}%.", "risk")
    return sorted(out, key=lambda r: -r["score"])
