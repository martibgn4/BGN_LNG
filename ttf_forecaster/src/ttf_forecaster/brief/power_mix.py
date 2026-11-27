"""Power Mix Generation section of the morning brief (D-080): German and French power prices and what moved them,
wind / solar / nuclear output and capacity (realised and forecast), thermal-fleet availability, the generation mix,
hourly shape, and the PowerFundamentalsModels stack-model fair value.

Read-only on the brief's inputs (``BriefData``); every number is in EUR/MWh (prices, costs) or GW (power, capacity)
unless a column says otherwise. The attribution and pass-through numbers are statistical descriptions of the recent
past (linear fits), not forecasts; the brief says so next to them.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ttf_forecaster.brief import analytics as A
from ttf_forecaster.brief.data import BriefData
from ttf_forecaster.data import power_forwards as PF
from ttf_forecaster.settings import PROJECT_ROOT

GW = 1e-3
LOCAL = "Europe/Amsterdam"
BERLIN = "Europe/Berlin"


def today(b: BriefData) -> pd.Timestamp:
    return b.as_of.tz_convert(LOCAL).tz_localize(None).normalize()


def obs(b: BriefData, sid: str) -> pd.Series:
    s = b.obs.get(sid)
    return s.dropna() if s is not None else pd.Series(dtype=float)


def total(b: BriefData, sids: list[str], scale: float = GW) -> pd.Series:
    """Sum of series on the days where every component is present (never a partial sum)."""
    parts = [obs(b, x) for x in sids]
    if not parts or any(p.empty for p in parts):
        return pd.Series(dtype=float)
    return pd.concat(parts, axis=1).dropna().sum(axis=1) * scale


def _pct(s: pd.Series, x: float) -> float:
    s = s.dropna()
    return float(100 * (s < x).mean()) if len(s) and np.isfinite(x) else np.nan


# ---------------------------------------------------------------------------------------------------------------
# Day-ahead prices
# ---------------------------------------------------------------------------------------------------------------

DA = [("DE base", "price.power_de.da_eur_mwh"), ("DE peak", "price.power_de.da_peak_eur_mwh"),
      ("FR base", "price.power_fr.da_eur_mwh"), ("FR peak", "price.power_fr.da_peak_eur_mwh")]


def da_series(b: BriefData, sid: str) -> pd.Series:
    """Day-ahead index by DELIVERY day (the store dates it by auction day; see ``analytics.to_delivery_day``)."""
    return A.to_delivery_day(obs(b, sid))


def _da_row(label: str, s: pd.Series) -> dict[str, Any] | None:
    s = s.dropna()
    if len(s) < 2:
        return None
    d, last = s.index[-1], float(s.iloc[-1])
    wk = s.get(d - pd.Timedelta(days=7), np.nan)
    yr = s.loc[d - pd.Timedelta(days=365):]
    ch = s.diff().loc[d - pd.Timedelta(days=365):].dropna()
    c1 = last - float(s.iloc[-2])
    return {"market": label, "day": d.strftime("%a %d %b"), "_day": d, "last": last, "chg_1d": c1, "chg_1w": last - wk,
            "avg_7d": float(s.iloc[-7:].mean()), "avg_30d": float(s.iloc[-30:].mean()), "pct_1y": _pct(yr, last),
            "z_1d": c1 / float(ch.std()) if len(ch) > 30 and ch.std() > 0 else np.nan}


def da_table(b: BriefData) -> pd.DataFrame:
    rows = [_da_row(lab, da_series(b, sid)) for lab, sid in DA]
    de, fr = da_series(b, DA[0][1]), da_series(b, DA[2][1])
    if len(de) and len(fr):
        rows.append(_da_row("DE − FR base", (de - fr).dropna()))
    return pd.DataFrame([r for r in rows if r])


def da_history(b: BriefData, days: int = 365) -> pd.DataFrame:
    return pd.DataFrame({lab: da_series(b, sid) for lab, sid in DA}).iloc[-days:]


# ---------------------------------------------------------------------------------------------------------------
# Fuel cost of a gas plant (same convention as the brief's fuel-switching section)
# ---------------------------------------------------------------------------------------------------------------

def _align(s: pd.Series, index: pd.Index, limit: int = 4) -> pd.Series:
    if s.empty:
        return pd.Series(np.nan, index=index)
    return s.reindex(index.union(s.index)).sort_index().ffill(limit=limit).reindex(index)


def eua_for_year(b: BriefData, year: int) -> pd.Series:
    """EUA December-``year`` settles by trade date (side table, same trade dates as power); the store's front EUA where
    that contract is missing."""
    pf = b.power_fwd
    if pf is not None and len(pf):
        e = pf.loc[(pf["product"] == "eua") & (pf["period"] == str(year))]
        if len(e):
            return e.set_index("trade_date")["settle"].sort_index()
    return obs(b, "price.eua.front_eur_t")


def eua_front(b: BriefData) -> pd.Series:
    """Front-December EUA: the store's series, extended with same-day side-table settles of the front December where the
    store has not caught up yet (its registry rule publishes EUA a day late)."""
    s = obs(b, "price.eua.front_eur_t")
    pf = b.power_fwd
    if pf is None or pf.empty:
        return s
    e = pf.loc[pf["product"] == "eua"]
    if e.empty:
        return s
    front = e.loc[e["trade_date"] <= e["last_trade_date"]].sort_values(["trade_date", "period"]).drop_duplicates("trade_date")
    f = front.set_index("trade_date")["settle"]
    tail = f.loc[f.index > s.index.max()] if len(s) else f
    return pd.concat([s, tail]).sort_index()


def _carbon(b: BriefData, index: pd.Index, year: int | None = None) -> pd.Series:
    return _align(eua_for_year(b, year) if year is not None else eua_front(b), index)


def gas_plant_cost(gas: pd.Series, eua: pd.Series, cfg: dict[str, Any]) -> pd.Series:
    p = cfg["power"]
    eg = float(p["gas_efficiency"])
    return gas / eg + eua * float(p["gas_t_co2_per_mwh_th"]) / eg


def period_months(tenor: str, period: str) -> list[pd.Timestamp]:
    start, end = PF.period_bounds(tenor, period)
    return list(pd.date_range(start, end - pd.Timedelta(days=1), freq="MS"))


def ttf_for_period(b: BriefData, tenor: str, period: str) -> pd.Series:
    """TTF price for a power delivery period on each trade date: the mean of the TTF monthly settles over its months;
    for a week, the TTF day-ahead (the month contract of a week in the current month has usually expired)."""
    if tenor == "W":
        return obs(b, "price.ttf.da_eur_mwh")
    w = b.curves.get("TTF")
    months = period_months(tenor, period)
    if w is None or any(m not in w.columns for m in months):
        return pd.Series(dtype=float)
    return w[months].mean(axis=1, skipna=False).dropna()


# ---------------------------------------------------------------------------------------------------------------
# EEX forwards: board, fixed-contract changes, fuel pass-through
# ---------------------------------------------------------------------------------------------------------------

SLOTS = {"W+1": ("W", 1), "M+1": ("M", 1), "M+2": ("M", 2), "Q+1": ("Q", 1), "Q+2": ("Q", 2), "Cal+1": ("Y", 1),
         "Cal+2": ("Y", 2)}
PRODUCT_LABEL = {"de_base": "DE base", "de_peak": "DE peak", "fr_base": "FR base", "fr_peak": "FR peak"}


def slot_period(tenor: str, k: int, t: pd.Timestamp) -> str:
    t = pd.Timestamp(t).normalize()
    if tenor == "W":
        iso = (t - pd.Timedelta(days=t.weekday()) + pd.Timedelta(weeks=k)).isocalendar()
        return f"{iso.year}-W{iso.week:02d}"
    return str(t.to_period({"M": "M", "Q": "Q", "Y": "Y"}[tenor]) + k)


def contract_label(tenor: str, period: str) -> str:
    if tenor == "W":
        y, w = period.split("-W")
        return f"Wk{w}-{y[2:]}"
    if tenor == "M":
        return pd.Period(period, "M").strftime("%b-%y")
    if tenor == "Q":
        p = pd.Period(period, "Q")
        return f"Q{p.quarter}-{str(p.year)[2:]}"
    return f"Cal-{period[2:]}"


def fwd_wide(pf: pd.DataFrame, product: str, tenor: str) -> pd.DataFrame:
    d = pf.loc[(pf["product"] == product) & (pf["tenor"] == tenor)]
    if d.empty:
        return pd.DataFrame()
    return d.pivot_table(index="trade_date", columns="period", values="settle", aggfunc="last").sort_index()


def _slot_changes(wide: pd.DataFrame, cost: dict[str, pd.Series], tenor: str, k: int, days: int) -> pd.DataFrame:
    """Daily fixed-contract changes of the slot's contract (the slot is re-evaluated each day; a pair of days only
    counts when both settles are of the same contract) with the gas-plant cost change of the same period."""
    rows = []
    idx = wide.index[-days - 1:]
    for d0, d1 in zip(idx[:-1], idx[1:]):
        per = slot_period(tenor, k, d1)
        if per not in wide.columns:
            continue
        y = wide.at[d1, per] - wide.at[d0, per]
        c = cost.get(per, pd.Series(dtype=float))
        x = (c.get(d1, np.nan) - c.get(d0, np.nan)) if len(c) else np.nan
        rows.append({"date": d1, "period": per, "dp": y, "dc": x})
    return pd.DataFrame(rows)


def passthrough(ch: pd.DataFrame) -> tuple[float, float, int]:
    """No-intercept slope of daily power-forward changes on gas-plant cost changes, its R², and the sample size."""
    d = ch.dropna(subset=["dp", "dc"]) if len(ch) else ch
    if len(d) < 40 or float((d["dc"] ** 2).sum()) == 0:
        return np.nan, np.nan, len(d)
    beta = float((d["dp"] * d["dc"]).sum() / (d["dc"] ** 2).sum())
    r2 = float(np.corrcoef(d["dp"], d["dc"])[0, 1] ** 2)
    return beta, r2, len(d)


def _nth_back(s: pd.Series, n: int) -> float:
    s = s.dropna()
    return float(s.iloc[-1] - s.iloc[-1 - n]) if len(s) > n else np.nan


def forward_board(b: BriefData, cfg: dict[str, Any], pf: pd.DataFrame) -> pd.DataFrame:
    """One row per (product, slot) at the latest EEX trade date: settle, fixed-contract changes, the gas-plant cost of
    the same delivery period, the 1y fuel pass-through and the split of the day's move into fuel and the rest."""
    if pf is None or pf.empty:
        return pd.DataFrame()
    pm = cfg["power_mix"]
    days = int(pm["passthrough_days"])
    p = cfg["power"]
    eg, ef = float(p["gas_efficiency"]), float(p["gas_t_co2_per_mwh_th"])
    rows = []
    for prod, slots in pm["board"].items():
        for slot in slots:
            tenor, k = SLOTS[slot]
            wide = fwd_wide(pf, prod, tenor)
            if wide.empty:
                continue
            t = wide.index[-1]
            per = slot_period(tenor, k, t)
            if per not in wide.columns or pd.isna(wide.at[t, per]):
                continue
            pers = {slot_period(tenor, k, d) for d in wide.index[-days - 1:]}
            gas = {q: ttf_for_period(b, tenor, q) for q in pers}
            eua = {q: _carbon(b, g.index, PF.period_bounds(tenor, q)[0].year) for q, g in gas.items()}
            cost = {q: gas_plant_cost(gas[q], eua[q], cfg).dropna() for q in pers}
            beta, r2, n = passthrough(_slot_changes(wide, cost, tenor, k, days))
            s = wide[per].dropna()
            c = cost.get(per, pd.Series(dtype=float))
            g, e = gas.get(per, pd.Series(dtype=float)), eua.get(per, pd.Series(dtype=float))
            prev = s.index[-2] if len(s) > 1 else None
            d_gas = (g.get(t, np.nan) - g.get(prev, np.nan)) / eg if prev is not None else np.nan
            d_co2 = (e.get(t, np.nan) - e.get(prev, np.nan)) * ef / eg if prev is not None else np.nan
            d1 = _nth_back(s, 1)
            expl_gas, expl_co2 = beta * d_gas, beta * d_co2
            expl = expl_gas + (expl_co2 if np.isfinite(expl_co2) else 0.0) if np.isfinite(expl_gas) else np.nan
            rows.append({"product": PRODUCT_LABEL[prod], "_product": prod, "slot": slot, "_tenor": tenor, "period": per,
                         "contract": contract_label(tenor, per), "trade_date": t, "last": float(s.iloc[-1]),
                         "chg_1d": d1, "chg_1w": _nth_back(s, 5), "chg_1m": _nth_back(s, 21),
                         "cost": float(c.get(t, np.nan)), "spark": float(s.iloc[-1] - c.get(t, np.nan)),
                         "chg_cost_1d": (d_gas + d_co2) if np.isfinite(d_gas) and np.isfinite(d_co2) else np.nan,
                         "beta": beta, "r2": r2, "n": n, "expl_gas": expl_gas, "expl_co2": expl_co2, "explained": expl,
                         "other": d1 - expl if np.isfinite(expl) else np.nan})
    return pd.DataFrame(rows)


def forward_history(pf: pd.DataFrame, product: str, slot: str, days: int = 365) -> pd.Series:
    """Settle of the slot's contract on each trade date (rolls at slot boundaries; for charts only, never for returns)."""
    tenor, k = SLOTS[slot]
    wide = fwd_wide(pf, product, tenor)
    if wide.empty:
        return pd.Series(dtype=float)
    vals = {d: wide.at[d, slot_period(tenor, k, d)] for d in wide.index[-days:] if slot_period(tenor, k, d) in wide.columns}
    return pd.Series(vals, dtype=float).dropna()


def forward_curve(pf: pd.DataFrame, product: str, lags: tuple[int, ...] = (0, 5, 21)) -> dict[str, pd.Series]:
    """Monthly + quarterly + yearly settles by delivery start for today and ``lags`` trade dates back (curve chart)."""
    out = {}
    d = pf.loc[(pf["product"] == product) & (pf["tenor"].isin(["M", "Q", "Y"]))]
    if d.empty:
        return out
    dates = sorted(d["trade_date"].unique())
    for lag in lags:
        if len(dates) <= lag:
            continue
        t = dates[-1 - lag]
        x = d.loc[d["trade_date"] == t]
        x = x.loc[x["delivery_start"] > t]
        out[pd.Timestamp(t).strftime("%d %b")] = x.set_index(["tenor", "delivery_start", "delivery_end"])["settle"]
    return out


# ---------------------------------------------------------------------------------------------------------------
# Day-ahead attribution: what moved the latest day-ahead price
# ---------------------------------------------------------------------------------------------------------------

DRIVERS = {
    "DE": {"price": "price.power_de.da_eur_mwh",
           "load": ["power.de.load_act_mw"], "wind": ["power.de.wind_onshore_gen_mw", "power.de.gen_wind_off_mw"],
           "solar": ["power.de.solar_gen_mw"],
           "efor": {"load": "efor.de.load_bbg_mw", "wind": "efor.de.wind_gen_bbg_mw", "solar": "efor.de.solar_gen_bbg_mw"}},
    "FR": {"price": "price.power_fr.da_eur_mwh",
           "load": ["power.fr.load_act_mw"], "wind": ["power.fr.gen_wind_on_mw"], "solar": ["power.fr.gen_solar_mw"],
           "efor": {"load": "efor.fr.load_bbg_mw", "wind": "efor.fr.wind_gen_dige_mw", "solar": "efor.fr.solar_gen_dige_mw"}},
}
EFOR_PREF = (("EFOR_ECMWF", "ens_mean"), ("EFOR_ECMWF", "deterministic"), ("EFOR_GFS", "ens_mean"), ("EFOR_GFS", "deterministic"))


def auction_cutoff(day: pd.Timestamp) -> pd.Timestamp:
    """The EPEX day-ahead auction for ``day`` closes at 12:00 Berlin time the day before."""
    return (pd.Timestamp(day).normalize() - pd.Timedelta(days=1) + pd.Timedelta(hours=12)).tz_localize(BERLIN).tz_convert("UTC")


def efor_at_auction(fc: pd.DataFrame, sid: str, day: pd.Timestamp) -> float:
    """Daily mean (GW) for delivery ``day`` from the latest EFOR run issued before that day's auction."""
    g = fc.loc[fc["series_id"] == sid] if len(fc) else fc
    if g.empty:
        return np.nan
    g = g.loc[g["issue_time"] <= auction_cutoff(day)]
    lo = pd.Timestamp(day).tz_localize(LOCAL).tz_convert("UTC")
    g = g.loc[(g["valid_time"] >= lo) & (g["valid_time"] < lo + pd.Timedelta(days=1))]
    for model, member in EFOR_PREF:
        h = g.loc[(g["model"] == model) & (g["member"] == member)]
        if h.empty:
            continue
        n = h.groupby("issue_time")["value"].count()
        ok = n[n >= 0.8 * n.max()].index
        if len(ok):
            return float(h.loc[h["issue_time"] == ok.max(), "value"].mean()) * GW
    return np.nan


def nuclear_available(b: BriefData, cfg: dict[str, Any]) -> pd.Series:
    """French nuclear available GW = fleet capacity - REMIT unavailable (realised rows of the BSRCH snapshots)."""
    u = obs(b, "power.fr.outage_nuclear_unavail_mw")
    return (float(cfg["power_mix"]["fr_nuclear_mw"]) - u) * GW if len(u) else u


def plan_value(b: BriefData, sid: str, day: pd.Timestamp, cutoff: pd.Timestamp) -> float:
    """Planned value (MW) for ``day`` in the latest outage snapshot issued by ``cutoff``."""
    fc = b.forecasts
    g = fc.loc[(fc["series_id"] == sid) & (fc["issue_time"] <= cutoff)] if len(fc) else fc
    if g.empty:
        return np.nan
    g = g.loc[g["issue_time"] == g["issue_time"].max()]
    v = g.loc[g["valid_time"].dt.tz_convert(LOCAL).dt.tz_localize(None).dt.normalize() == pd.Timestamp(day), "value"]
    return float(v.iloc[0]) if len(v) else np.nan


def driver_frame(b: BriefData, cfg: dict[str, Any], country: str) -> pd.DataFrame:
    """Daily realised drivers by delivery day: residual load (load - wind - solar, GW), gas-plant cost of the gas
    traded the day before (EUR/MWh), Saturday / Sunday flags and, for France, nuclear available (GW)."""
    spec = DRIVERS[country]
    load, wind, solar = total(b, spec["load"]), total(b, spec["wind"]), total(b, spec["solar"])
    price = da_series(b, spec["price"])
    idx = price.index
    gas = obs(b, "price.ttf.da_eur_mwh")
    full = pd.date_range(min(idx.min(), gas.index.min()) if len(gas) else idx.min(), idx.max() + pd.Timedelta(days=2))
    gas_d = gas.reindex(full).ffill(limit=4)
    cost = gas_plant_cost(gas_d, _carbon(b, full), cfg).shift(1)  # gas traded on D-1 for delivery D
    df = pd.DataFrame({"price": price, "rl": load - wind - solar, "load": load, "wind": wind, "solar": solar,
                       "cost": cost.reindex(idx)})
    df["sat"] = (df.index.dayofweek == 5).astype(float)
    df["sun"] = (df.index.dayofweek == 6).astype(float)
    if country == "FR":
        df["nuc"] = nuclear_available(b, cfg).reindex(df.index)
    return df


def ols(y: pd.Series, X: pd.DataFrame) -> tuple[pd.Series, float]:
    Xm = np.column_stack([np.ones(len(X)), X.to_numpy(float)])
    coef, *_ = np.linalg.lstsq(Xm, y.to_numpy(float), rcond=None)
    fit = Xm @ coef
    ss = float(((y - y.mean()) ** 2).sum())
    r2 = 1 - float(((y.to_numpy() - fit) ** 2).sum()) / ss if ss > 0 else np.nan
    return pd.Series(coef, index=["const", *X.columns]), r2


DRIVER_LABEL = {"rl": ("Residual load (load − wind − solar)", "GW"), "cost": ("Gas-plant cost (TTF DA + CO2)", "EUR/MWh"),
                "nuc": ("French nuclear available", "GW"), "sat": ("Saturday", "flag"), "sun": ("Sunday", "flag")}


def da_attribution(b: BriefData, cfg: dict[str, Any], country: str) -> dict[str, Any]:
    """Linear fit of the daily day-ahead base price on its drivers over the last ``regression_days`` delivery days with
    realised data, then the latest day-on-day change split into driver contributions. For delivery days whose actuals
    are not published yet, residual load comes from the EFOR run the market saw before the auction; nuclear from the
    REMIT plan of that time. Both days of a comparison use the same source."""
    pm = cfg["power_mix"]
    df = driver_frame(b, cfg, country)
    xs = ["rl", "cost", "sat", "sun"] + (["nuc"] if country == "FR" else [])
    fit = df.dropna(subset=["price", *xs]).iloc[-int(pm["regression_days"]):]
    price = df["price"].dropna()
    if len(fit) < 40 or len(price) < 2:
        return {}
    coef, r2 = ols(fit["price"], fit[xs])
    d1, d0 = price.index[-1], price.index[-2]
    vals = {}
    realised = all(pd.notna(df.at[d, "rl"]) for d in (d0, d1))
    src = "realised (Bloomberg / ENTSO-E actuals)"
    if not realised:
        e = DRIVERS[country]["efor"]
        for d in (d0, d1):
            vals[d] = {"rl": efor_at_auction(b.forecasts, e["load"], d) - efor_at_auction(b.forecasts, e["wind"], d)
                       - efor_at_auction(b.forecasts, e["solar"], d)}
        src = "EFOR forecast available before each auction"
    for d in (d0, d1):
        v = vals.setdefault(d, {"rl": df.at[d, "rl"]})
        v.update({"cost": df.at[d, "cost"], "sat": df.at[d, "sat"], "sun": df.at[d, "sun"]})
        if country == "FR":
            nuc = df.at[d, "nuc"]
            if pd.isna(nuc):
                u = plan_value(b, "power.fr.outage_nuclear_unavail_mw", d, auction_cutoff(d))
                nuc = (float(pm["fr_nuclear_mw"]) - u) * GW if np.isfinite(u) else np.nan
            v["nuc"] = nuc
    rows = []
    for x in xs:
        a, z = vals[d0][x], vals[d1][x]
        lab, unit = DRIVER_LABEL[x]
        rows.append({"driver": lab, "unit": unit, "prev": a, "value": z, "change": z - a, "coef": float(coef[x]),
                     "contribution": float(coef[x] * (z - a)) if np.isfinite(z - a) else np.nan})
    tab = pd.DataFrame(rows)
    dp = float(price.iloc[-1] - price.iloc[-2])
    expl = float(tab["contribution"].sum(min_count=1))
    tab = pd.concat([tab, pd.DataFrame([{"driver": "Not explained by the fit", "unit": "", "contribution": dp - expl}])],
                    ignore_index=True)
    main = tab.iloc[:-1].dropna(subset=["contribution"])
    top = main.loc[main["contribution"].abs().idxmax()] if len(main) else None
    return {"country": country, "day": d1, "prev_day": d0, "price": float(price.iloc[-1]), "price_prev": float(price.iloc[-2]),
            "change": dp, "table": tab, "r2": r2, "n": len(fit), "fit_from": fit.index[0], "fit_to": fit.index[-1],
            "source": src, "top": top, "explained": expl}


# ---------------------------------------------------------------------------------------------------------------
# Renewables: capacity, realised, normal, EFOR forecast
# ---------------------------------------------------------------------------------------------------------------

RENEWABLES = {
    "DE wind": {"gen": ["power.de.wind_onshore_gen_mw", "power.de.gen_wind_off_mw"],
                "cap": ["power.de.wind_on_cap_mw", "power.de.wind_off_cap_mw"], "efor": "efor.de.wind_gen_bbg_mw"},
    "DE solar": {"gen": ["power.de.solar_gen_mw"], "cap": ["power.de.solar_cap_mw"], "efor": "efor.de.solar_gen_bbg_mw"},
    "FR wind": {"gen": ["power.fr.gen_wind_on_mw"], "cap": ["power.fr.wind_on_cap_mw"], "efor": "efor.fr.wind_gen_dige_mw"},
    "FR solar": {"gen": ["power.fr.gen_solar_mw"], "cap": ["power.fr.solar_cap_mw"], "efor": "efor.fr.solar_gen_dige_mw"},
}


def capacity_points(b: BriefData, sids: list[str]) -> pd.Series:
    """Installed capacity (GW) at each year-end point of the annual Bloomberg/BNEF series."""
    return total(b, sids)


def capacity_daily(points: pd.Series, until: pd.Timestamp) -> pd.Series:
    """Daily capacity: linear between year-end points, extrapolated past the last one at the last year's pace."""
    p = points.dropna()
    if len(p) < 2:
        return pd.Series(dtype=float)
    idx = pd.date_range(p.index[0], max(pd.Timestamp(until), p.index[-1]), freq="D")
    s = p.reindex(idx.union(p.index)).interpolate("time").reindex(idx)
    slope = (p.iloc[-1] - p.iloc[-2]) / max((p.index[-1] - p.index[-2]).days, 1)
    after = idx > p.index[-1]
    s.loc[after] = p.iloc[-1] + slope * (idx[after] - p.index[-1]).days
    return s


def _mmdd(idx: pd.DatetimeIndex) -> pd.Index:
    return pd.Index(idx.strftime("%m-%d"))


def lf_normal(gen: pd.Series, cap: pd.Series, years: list[int]) -> pd.DataFrame:
    """Load factor (7-day centred mean) by calendar day: mean, min and max over ``years``."""
    lf = (gen / cap.reindex(gen.index)).dropna().clip(0, 1)
    lf7 = lf.rolling(7, center=True, min_periods=4).mean()
    cols = {}
    for y in years:
        s = lf7.loc[str(y)]
        s = s.loc[_mmdd(s.index) != "02-29"]
        if len(s) > 300:
            cols[y] = pd.Series(s.values, index=_mmdd(s.index))
    if not cols:
        return pd.DataFrame(columns=["mean", "min", "max"])
    w = pd.DataFrame(cols)
    return pd.DataFrame({"mean": w.mean(axis=1), "min": w.min(axis=1), "max": w.max(axis=1)})


def _on_days(norm: pd.DataFrame, col: str, cap: pd.Series, days: pd.DatetimeIndex) -> pd.Series:
    key = _mmdd(days).where(_mmdd(days) != "02-29", "02-28")
    return pd.Series(norm[col].reindex(key).values, index=days) * cap.reindex(days).values


def renewables_view(b: BriefData, cfg: dict[str, Any], back: int = 60, ahead: int = 14) -> dict[str, Any]:
    t0 = today(b)
    nyears = int(cfg["power_mix"]["normal_years"])
    years = list(range(t0.year - nyears, t0.year))
    rows, series = [], {}
    for name, spec in RENEWABLES.items():
        gen = total(b, spec["gen"])
        pts = capacity_points(b, spec["cap"])
        cap = capacity_daily(pts, t0 + pd.Timedelta(days=ahead + 400))
        if gen.empty or cap.empty:
            continue
        norm = lf_normal(gen, cap, years)
        fc, prev, issue = A._efor_daily(b, cfg, spec["efor"], GW)
        fut = pd.date_range(t0, periods=ahead, freq="D")
        past = pd.date_range(t0 - pd.Timedelta(days=back), t0 - pd.Timedelta(days=1), freq="D")
        allx = past.append(fut)
        n_mean, n_lo, n_hi = (_on_days(norm, c, cap, allx) for c in ("mean", "min", "max"))
        fc, prev = fc.reindex(fut), prev.reindex(fut)
        g7 = gen.iloc[-7:]
        both = fc.notna() & prev.notna()
        end_next = pd.Timestamp(f"{t0.year + 1}-12-31")
        rows.append({"series": name, "cap_now": float(cap.get(t0, np.nan)), "cap_points_last": pts.index[-1],
                     "cap_last_point": float(pts.iloc[-1]), "cap_end_next": float(cap.get(end_next, np.nan)),
                     "last_day": gen.index[-1].strftime("%a %d %b"), "last": float(gen.iloc[-1]),
                     "avg_7d": float(g7.mean()), "lf_7d": 100 * float(g7.mean() / cap.reindex(g7.index).mean()),
                     "normal_7d": float(_on_days(norm, "mean", cap, g7.index).mean()),
                     "fc_7d": float(fc.iloc[:7].mean()) if fc.iloc[:7].notna().sum() >= 5 else np.nan,
                     "normal_next7": float(n_mean.reindex(fut[:7]).mean()),
                     "fc_wk2": float(fc.iloc[7:14].mean()) if fc.iloc[7:14].notna().sum() >= 4 else np.nan,
                     "fc_days": int(fc.notna().sum()),
                     "revision": float((fc - prev)[both].mean()) if both.any() else np.nan,
                     "issue": issue})
        rows[-1]["fc_vs_normal"] = rows[-1]["fc_7d"] - rows[-1]["normal_next7"]
        series[name] = {"realised": gen.reindex(past), "fc": fc, "prev": prev, "normal": n_mean, "lo": n_lo, "hi": n_hi,
                        "points": pts, "cap": cap}
    return {"table": pd.DataFrame(rows), "series": series, "years": years}


# ---------------------------------------------------------------------------------------------------------------
# Outage plans (REMIT via BSRCH): French nuclear and the thermal fleets
# ---------------------------------------------------------------------------------------------------------------

def _runs(b: BriefData, sids: list[str]) -> pd.DataFrame:
    fc = b.forecasts
    if fc is None or fc.empty:
        return pd.DataFrame()
    g = fc.loc[fc["series_id"].isin(sids), ["series_id", "issue_time", "valid_time", "value"]]
    return g.assign(day=g["valid_time"].dt.tz_convert(LOCAL).dt.tz_localize(None).dt.normalize())


def plan(b: BriefData, sids: list[str], before: pd.Timestamp | None = None) -> tuple[pd.Series, pd.Timestamp | None]:
    """Summed planned unavailable MW by day from the latest snapshot (issued by ``before``) holding every component."""
    g = _runs(b, sids)
    if g.empty:
        return pd.Series(dtype=float), None
    if before is not None:
        g = g.loc[g["issue_time"] <= before]
    ok = g.groupby("issue_time")["series_id"].nunique()
    ok = ok[ok == len(sids)].index
    if not len(ok):
        return pd.Series(dtype=float), None
    t = ok.max()
    s = g.loc[g["issue_time"] == t].pivot_table(index="day", columns="series_id", values="value", aggfunc="last")
    return s.dropna().sum(axis=1), t


def outage_fuels(cfg: dict[str, Any], country: str) -> dict[str, list[str]]:
    return {f: [f"power.{country}.outage_{c}_unavail_mw" for c in cols]
            for f, cols in cfg["power_mix"]["outages"][country].items()}


def nuclear_view(b: BriefData, cfg: dict[str, Any], back: int = 365, ahead: int = 365) -> dict[str, Any]:
    pm = cfg["power_mix"]
    cap = float(pm["fr_nuclear_mw"]) * GW
    sid = "power.fr.outage_nuclear_unavail_mw"
    t0 = today(b)
    out_r = obs(b, "power.fr.gen_nuclear_mw") * GW
    un_r = obs(b, sid) * GW
    p_now, iss = plan(b, [sid])
    if iss is None:
        return {}
    p_wk, iss_wk = plan(b, [sid], iss - pd.Timedelta(days=6, hours=12))
    p_now, p_wk = p_now * GW, p_wk * GW
    av_r, av_p, av_w = cap - un_r, cap - p_now, cap - p_wk
    nxt = pd.date_range(t0, periods=28, freq="D")
    # Monthly view of the plan for the next 12 months against last year's realised availability and output
    months = pd.date_range(t0.to_period("M").to_timestamp(), periods=12, freq="MS")
    mrow = []
    for m in months:
        rng = pd.date_range(max(m, t0), m + pd.offsets.MonthEnd(0), freq="D")
        ly = pd.date_range(m - pd.DateOffset(years=1), m - pd.DateOffset(years=1) + pd.offsets.MonthEnd(0), freq="D")
        mrow.append({"month": m.strftime("%b-%y"), "avail_plan": float(av_p.reindex(rng).mean()),
                     "avail_plan_wk": float(av_w.reindex(rng).mean()) if len(av_w) else np.nan,
                     "avail_ly": float(av_r.reindex(ly).mean()) if av_r.reindex(ly).notna().sum() > 20 else np.nan,
                     "output_ly": float(out_r.reindex(ly).mean()) if out_r.reindex(ly).notna().sum() > 20 else np.nan})
    mt = pd.DataFrame(mrow)
    mt["revision"] = mt["avail_plan"] - mt["avail_plan_wk"]
    mt["vs_ly"] = mt["avail_plan"] - mt["avail_ly"]
    yr = (out_r + un_r).dropna().loc[t0 - pd.Timedelta(days=365):]
    return {"cap": cap, "issue": iss, "issue_wk": iss_wk, "output": out_r.loc[t0 - pd.Timedelta(days=back):],
            "output_ly": out_r, "avail_real": av_r.loc[t0 - pd.Timedelta(days=back):],
            "avail_plan": av_p.loc[t0: t0 + pd.Timedelta(days=ahead)], "avail_plan_wk": av_w.loc[t0: t0 + pd.Timedelta(days=ahead)],
            "now": float(av_p.get(t0, np.nan)), "unavail_now": float(p_now.get(t0, np.nan)),
            "next28": float(av_p.reindex(nxt).mean()), "next28_wk": float(av_w.reindex(nxt).mean()) if len(av_w) else np.nan,
            "last_output": float(out_r.iloc[-1]) if len(out_r) else np.nan,
            "last_output_day": out_r.index[-1] if len(out_r) else None,
            "output_7d": float(out_r.iloc[-7:].mean()) if len(out_r) else np.nan,
            "implied_cap": float(yr.quantile(0.99)) if len(yr) > 100 else np.nan, "monthly": mt}


GEN_FOR_FUEL = {"de": {"lignite": ["power.de.gen_lignite_mw"], "hard_coal": ["power.de.gen_coal_mw"],
                       "gas": ["power.de.gen_gas_mw"], "oil": []},
                "fr": {"nuclear": ["power.fr.gen_nuclear_mw"], "gas": ["power.fr.gen_gas_mw"], "coal": ["power.fr.gen_coal_mw"],
                       "hydro": ["power.fr.gen_hydro_ror_mw", "power.fr.gen_hydro_res_mw"], "oil": []}}
FUEL_LABEL = {"lignite": "Lignite", "hard_coal": "Hard coal", "gas": "Gas", "oil": "Oil", "nuclear": "Nuclear",
              "coal": "Coal", "hydro": "Hydro"}


def thermal_view(b: BriefData, cfg: dict[str, Any], back: int = 180, ahead: int = 180) -> dict[str, Any]:
    pm = cfg["power_mix"]
    t0 = today(b)
    nxt = pd.date_range(t0, periods=28, freq="D")
    m1 = pd.date_range((t0 + pd.offsets.MonthBegin(1)).normalize(), (t0 + pd.offsets.MonthBegin(1)).normalize()
                       + pd.offsets.MonthEnd(0), freq="D")
    rows, frames = [], {}
    for country in ("de", "fr"):
        inst = (pm.get("installed_gw") or {}).get(country) or {}
        real, plans = {}, {}
        for fuel, sids in outage_fuels(cfg, country).items():
            r = total(b, sids)
            p, iss = plan(b, sids)
            if p.empty and r.empty:
                continue
            p = p * GW
            pw, _ = plan(b, sids, iss - pd.Timedelta(days=6, hours=12)) if iss is not None else (pd.Series(dtype=float), None)
            pw = pw * GW
            real[fuel], plans[fuel] = r, p
            gen = total(b, GEN_FOR_FUEL[country].get(fuel, [])) if GEN_FOR_FUEL[country].get(fuel) else pd.Series(dtype=float)
            ins = inst.get(fuel)
            un_now = float(p.get(t0, r.iloc[-1] if len(r) else np.nan))
            avail = (ins - un_now) if ins is not None else np.nan
            g7 = float(gen.iloc[-7:].mean()) if len(gen) else np.nan
            rows.append({"country": country.upper(), "fuel": FUEL_LABEL[fuel], "installed": ins if ins is not None else np.nan,
                         "unavail_now": un_now, "avail_now": avail,
                         "avail_pct": 100 * avail / ins if ins else np.nan,
                         "unavail_28d": float(p.reindex(nxt).mean()), "unavail_m1": float(p.reindex(m1).mean()),
                         "rev_28d": float(p.reindex(nxt).mean() - pw.reindex(nxt).mean()) if len(pw) else np.nan,
                         "unavail_ly": float(r.reindex(nxt - pd.DateOffset(years=1)).mean()) if len(r) else np.nan,
                         "gen_7d": g7, "util": 100 * g7 / avail if np.isfinite(avail) and avail > 0 and np.isfinite(g7) else np.nan})
        if real:
            frames[country] = {"real": pd.DataFrame(real).loc[t0 - pd.Timedelta(days=back): t0 - pd.Timedelta(days=1)],
                               "plan": pd.DataFrame(plans).loc[t0: t0 + pd.Timedelta(days=ahead)]}
    return {"table": pd.DataFrame(rows), "frames": frames, "m1": m1[0].strftime("%b-%y")}


# ---------------------------------------------------------------------------------------------------------------
# Generation mix (daily, Bloomberg / ENTSO-E actuals) and hourly shape (SMARD)
# ---------------------------------------------------------------------------------------------------------------

MIX = {"de": {"Lignite": ["power.de.gen_lignite_mw"], "Hard coal": ["power.de.gen_coal_mw"], "Gas": ["power.de.gen_gas_mw"],
              "Biomass": ["power.de.gen_biomass_mw"], "Hydro": ["power.de.gen_hydro_ror_mw", "power.de.gen_hydro_res_mw"],
              "Pumped storage": ["power.de.gen_pumped_storage_mw"], "Wind": ["power.de.wind_onshore_gen_mw", "power.de.gen_wind_off_mw"],
              "Solar": ["power.de.solar_gen_mw"]},
       "fr": {"Nuclear": ["power.fr.gen_nuclear_mw"], "Hydro": ["power.fr.gen_hydro_ror_mw", "power.fr.gen_hydro_res_mw"],
              "Gas": ["power.fr.gen_gas_mw"], "Coal": ["power.fr.gen_coal_mw"], "Biomass": ["power.fr.gen_biomass_mw"],
              "Pumped storage": ["power.fr.gen_pumped_storage_mw"], "Wind": ["power.fr.gen_wind_on_mw"],
              "Solar": ["power.fr.gen_solar_mw"]}}
LOAD = {"de": ["power.de.load_act_mw"], "fr": ["power.fr.load_act_mw"]}


def mix_view(b: BriefData, cfg: dict[str, Any], days: int = 120) -> dict[str, Any]:
    out, rows = {}, []
    for c, spec in MIX.items():
        df = pd.DataFrame({k: total(b, v) for k, v in spec.items()})
        df = df.loc[df.notna().sum(axis=1) >= len(spec) - 1]
        if df.empty:
            continue
        load = total(b, LOAD[c])
        out[c] = {"gen": df.iloc[-days:], "load": load.reindex(df.index[-days:])}
        last = df.index[-1]
        cur = df.iloc[-7:]
        ly = df.loc[last - pd.DateOffset(years=1) - pd.Timedelta(days=6): last - pd.DateOffset(years=1)]
        pr = df.iloc[-37:-7]
        tot = float(cur.sum(axis=1).mean())
        for k in spec:
            if k not in df:
                continue
            v = float(cur[k].mean())
            rows.append({"country": c.upper(), "fuel": k, "avg_7d": v, "share": 100 * v / tot if tot else np.nan,
                         "vs_prior_30d": v - float(pr[k].mean()) if len(pr) else np.nan,
                         "vs_ly": v - float(ly[k].mean()) if len(ly) else np.nan, "last_day": last.strftime("%d %b")})
        if len(load):
            lv = float(load.reindex(cur.index).mean())
            lly = float(load.reindex(ly.index).mean()) if len(ly) else np.nan
            rows.append({"country": c.upper(), "fuel": "Load (actual)", "avg_7d": lv, "share": np.nan,
                         "vs_prior_30d": lv - float(load.reindex(pr.index).mean()) if len(pr) else np.nan,
                         "vs_ly": lv - lly, "last_day": last.strftime("%d %b")})
    eg = float(cfg["power"]["gas_efficiency"])
    gas = out.get("de", {}).get("gen", pd.DataFrame()).get("Gas")
    burn = None
    if gas is not None and len(gas):
        full = total(b, MIX["de"]["Gas"])
        g7 = float(full.iloc[-7:].mean())
        ly = full.loc[full.index[-1] - pd.DateOffset(years=1) - pd.Timedelta(days=6): full.index[-1] - pd.DateOffset(years=1)]
        burn = {"gw_7d": g7, "gwhd_7d": g7 * 24 / eg, "gwhd_ly": float(ly.mean()) * 24 / eg if len(ly) else np.nan,
                "eff": eg, "last": full.index[-1]}
    return {"series": out, "table": pd.DataFrame(rows), "de_gas_burn": burn}


SMARD_FUELS = [("Wind", ["gen_wind_onshore", "gen_wind_offshore"]), ("Solar", ["gen_solar"]),
               ("Biomass, hydro, other RES", ["gen_biomass", "gen_hydro", "gen_other_renewable"]),
               ("Lignite", ["gen_lignite"]), ("Hard coal", ["gen_hard_coal"]), ("Gas", ["gen_gas"]),
               ("Other conventional", ["gen_other_conventional"]), ("Pumped storage", ["gen_pumped_storage"])]


def hourly_view(b: BriefData, days: int = 7) -> dict[str, Any]:
    """SMARD hourly: day-ahead profiles (latest delivery day, the day before, a week before) and the German hourly mix."""
    w = b.smard
    if w is None or w.empty:
        return {}
    loc = w.copy()
    loc.index = loc.index.tz_convert(BERLIN)
    prof = {}
    for c, col in (("DE", "price_de"), ("FR", "price_fr")):
        if col not in loc:
            continue
        s = loc[col].dropna()
        if s.empty:
            continue
        day = s.index[-1].normalize()
        if s.loc[day:].size < 20:  # incomplete last day
            day = day - pd.Timedelta(days=1)
        curves = {}
        for lab, d in (("latest", day), ("day before", day - pd.Timedelta(days=1)), ("week before", day - pd.Timedelta(days=7))):
            x = s.loc[d: d + pd.Timedelta(hours=23, minutes=59)]
            if len(x):
                curves[f"{d:%a %d %b}"] = pd.Series(x.values, index=x.index.hour + x.index.minute / 60)
        stats = s.loc[day: day + pd.Timedelta(hours=23, minutes=59)]
        prof[c] = {"curves": curves, "day": day, "min": float(stats.min()), "max": float(stats.max()),
                   "neg_hours": int((stats < 0).sum()), "evening_peak": float(stats.between_time("17:00", "20:59").mean())
                   if len(stats) else np.nan, "solar_hours": float(stats.between_time("11:00", "14:59").mean()) if len(stats) else np.nan}
    gen_cols = [c for _, cols in SMARD_FUELS for c in cols]
    mix = pd.DataFrame()
    if all(c in loc for c in gen_cols):
        g = loc[gen_cols].dropna(how="all")
        g = g.loc[g.index >= g.index.max() - pd.Timedelta(days=days)]
        mix = pd.DataFrame({lab: g[cols].sum(axis=1, min_count=len(cols)) * GW for lab, cols in SMARD_FUELS}).dropna()
    price = loc["price_de"].reindex(mix.index) if "price_de" in loc and len(mix) else pd.Series(dtype=float)
    load = loc["load"].reindex(mix.index) * GW if "load" in loc and len(mix) else pd.Series(dtype=float)
    return {"profiles": prof, "mix": mix, "price": price, "load": load}


# ---------------------------------------------------------------------------------------------------------------
# Stack-model fair value (PowerFundamentalsModels/power_stack)
# ---------------------------------------------------------------------------------------------------------------

def _bilinear(grid: pd.DataFrame, value: str, ttf: float, eua: float) -> float:
    """Interpolate ``value`` on the (eua, ttf_cal) grid; clamps at the grid edges."""
    piv = grid.pivot_table(index="eua", columns="ttf_cal", values=value).sort_index().sort_index(axis=1)
    at_eua = [np.interp(ttf, piv.columns.to_numpy(float), piv.loc[e].to_numpy(float)) for e in piv.index]
    return float(np.interp(eua, piv.index.to_numpy(float), at_eua))


def stack_model_view(b: BriefData, cfg: dict[str, Any], pf: pd.DataFrame) -> dict[str, Any]:
    sm = (cfg.get("power_mix") or {}).get("stack_model") or {}
    fv_path = PROJECT_ROOT / str(sm.get("fv_file", ""))
    if not sm or not fv_path.is_file():
        return {}
    fv = pd.read_csv(fv_path, parse_dates=["asof"])
    asof = fv["asof"].max()
    fv = fv.loc[fv["asof"] == asof]
    sens_path = PROJECT_ROOT / str(sm.get("sensitivity_file", ""))
    grid = pd.read_csv(sens_path) if sens_path.is_file() else pd.DataFrame()
    rows = []
    for _, r in fv.iterrows():
        prod = f"de_{r['load']}"
        tenor = {"M": "M", "Q": "Q", "C": "Y"}[str(r["product"])[0]]
        per = str(r["period"])
        d = pf.loc[(pf["product"] == prod) & (pf["tenor"] == tenor) & (pf["period"] == per)].sort_values("trade_date") \
            if len(pf) else pf
        if d.empty:
            continue
        last = d.iloc[-1]
        row = {"product": f"DE {r['load']}", "contract": contract_label(tenor, per), "fv": float(r["fv_mean"]),
               "fv_p10": float(r["fv_p10"]), "fv_p90": float(r["fv_p90"]), "settle_asof": float(r["settle"]),
               "settle_now": float(last["settle"]), "settle_day": last["trade_date"], "fv_now": np.nan}
        if tenor == "Y" and len(grid):
            ttf = ttf_for_period(b, "Y", per)
            eua = eua_for_year(b, int(per))  # the model prices Cal-Y with EUA Dec-Y
            t1 = ttf.index[-1] if len(ttf) else None
            t0 = ttf.index[ttf.index <= asof][-1] if len(ttf) and (ttf.index <= asof).any() else None
            e0, e1 = (float(eua.loc[:t].iloc[-1]) if t is not None and len(eua.loc[:t]) else np.nan for t in (t0, t1))
            if t0 is not None and np.isfinite(e0) and np.isfinite(e1):
                col = f"cal_{r['load']}"
                row["fv_now"] = row["fv"] + _bilinear(grid, col, float(ttf.loc[t1]), e1) - _bilinear(grid, col, float(ttf.loc[t0]), e0)
                row["ttf_move"], row["eua_move"] = float(ttf.loc[t1] - ttf.loc[t0]), e1 - e0
        row["gap_now"] = row["settle_now"] - (row["fv_now"] if np.isfinite(row["fv_now"]) else row["fv"])
        rows.append(row)
    age = (today(b) - asof).days
    return {"table": pd.DataFrame(rows), "asof": asof, "age_days": age, "stale": age > int(sm.get("max_age_days", 21)),
            "source": str(sm.get("fv_file"))}


# ---------------------------------------------------------------------------------------------------------------
# Section view and headline insights
# ---------------------------------------------------------------------------------------------------------------

def view(b: BriefData, cfg: dict[str, Any]) -> dict[str, Any]:
    pf = b.power_fwd
    v: dict[str, Any] = {"da": da_table(b), "da_hist": da_history(b), "board": forward_board(b, cfg, pf),
                         "attr": {c: da_attribution(b, cfg, c) for c in ("DE", "FR")}, "ren": renewables_view(b, cfg),
                         "nuc": nuclear_view(b, cfg), "thermal": thermal_view(b, cfg), "mix": mix_view(b, cfg),
                         "hourly": hourly_view(b), "stack": stack_model_view(b, cfg, pf)}
    v["fwd_hist"] = {p: {s: forward_history(pf, p, s) for s in ("M+1", "Q+1", "Cal+1")} for p in PRODUCT_LABEL} \
        if pf is not None and len(pf) else {}
    v["curves"] = {p: forward_curve(pf, p) for p in ("de_base", "fr_base")} if pf is not None and len(pf) else {}
    return v


def _f(x: float, nd: int = 1) -> str:
    return f"{x:+.{nd}f}" if x is not None and np.isfinite(x) else "n/a"


def cause_text(a: dict[str, Any]) -> str:
    """One clause on the probable cause, honest about how much of the move the driver fit accounts for."""
    top, dp, ex = a.get("top"), a["change"], a["explained"]
    if top is None or not np.isfinite(ex):
        return "drivers not available for both days"
    lead = f"{top['driver'].split(' (')[0].lower()} {_f(top['change'], 1)} {top['unit']} ({_f(top['contribution'], 0)} EUR/MWh)"
    if np.sign(ex) == np.sign(dp) and abs(dp - ex) <= abs(dp):
        return f"drivers account for {_f(ex, 0)} of it, mainly {lead}"
    return (f"the driver fit does not explain it: drivers point to {_f(ex, 0)} (mainly {lead}), so {_f(dp - ex, 0)} EUR/MWh "
            "came from outside the fit (neighbours, outages, bidding, forecast misses)")


def insights(v: dict[str, Any]) -> list[tuple[float, str, str]]:
    """(score, tag, text) for the brief's headline list; power moves are tagged by their gas read-across."""
    out: list[tuple[float, str, str]] = []
    da = v.get("da")
    for c in ("DE", "FR"):
        a = (v.get("attr") or {}).get(c) or {}
        r = da.loc[da["market"] == f"{c} base"] if da is not None and len(da) else pd.DataFrame()
        if not a or r.empty:
            continue
        r = r.iloc[0]
        out.append((abs(r["z_1d"]) if np.isfinite(r["z_1d"]) else 0.5, "bullish" if r["chg_1d"] > 0 else "bearish",
                    f"{c} day-ahead base {r['last']:.1f} EUR/MWh for {r['day']} ({_f(r['chg_1d'])} d/d, {_f(r['chg_1w'])} w/w); "
                    f"{cause_text(a)}."))
    bd = v.get("board")
    if bd is not None and len(bd):
        for prod in ("DE base", "FR base"):
            x = bd.loc[(bd["product"] == prod) & (bd["slot"] == "Cal+1")]
            if x.empty:
                continue
            x = x.iloc[0]
            out.append((abs(x["chg_1d"]) / 3 + 0.3, "bullish" if x["chg_1d"] > 0 else "bearish",
                        f"EEX {prod} {x['contract']} settled {x['last']:.2f} ({_f(x['chg_1d'], 2)} d/d, {_f(x['chg_1w'], 2)} w/w); "
                        f"fuel pass-through explains {_f(x['explained'], 2)} (gas {_f(x['expl_gas'], 2)}, CO2 {_f(x['expl_co2'], 2)}; "
                        f"β {x['beta']:.2f}), power-specific {_f(x['other'], 2)}. Clean spark vs a "
                        f"gas plant {x['spark']:+.1f} EUR/MWh."))
    rt = (v.get("ren") or {}).get("table")
    if rt is not None and len(rt):
        for _, r in rt.loc[rt["series"].isin(["DE wind", "FR wind"])].iterrows():
            if np.isfinite(r["fc_vs_normal"]):
                out.append((abs(r["fc_vs_normal"]) / 3, "bullish" if r["fc_vs_normal"] < 0 else "bearish",
                            f"{r['series']} next 7 days {r['fc_7d']:.1f} GW (EFOR) vs {r['normal_next7']:.1f} GW normal "
                            f"({_f(r['fc_vs_normal'])} GW); revision vs previous run {_f(r['revision'])} GW. "
                            + ("Less wind means more gas burn." if r["fc_vs_normal"] < 0 else "More wind displaces gas burn.")))
    n = v.get("nuc") or {}
    if n:
        rev = n["next28"] - n["next28_wk"]
        out.append((abs(rev) / 0.7 + 0.2, "bullish" if rev < 0 else ("bearish" if rev > 0 else "info"),
                    f"French nuclear available {n['now']:.1f} GW today ({n['unavail_now']:.1f} GW out on REMIT); next 28 days "
                    f"{n['next28']:.1f} GW, {_f(rev)} GW vs the plan a week ago. Output {n['output_7d']:.1f} GW (7d)."))
    th = (v.get("thermal") or {}).get("table")
    if th is not None and len(th):
        de = th.loc[th["country"] == "DE"]
        if len(de):
            rev = float(de["rev_28d"].sum())
            out.append((abs(rev) / 1.0, "bullish" if rev > 0 else "info",
                        f"German thermal outages (REMIT) next 28 days: "
                        + ", ".join(f"{r['fuel'].lower()} {r['unavail_28d']:.1f} GW" for _, r in de.iterrows())
                        + f"; {_f(rev)} GW vs the plan a week ago."))
    burn = (v.get("mix") or {}).get("de_gas_burn")
    if burn and np.isfinite(burn["gwhd_ly"]):
        d = burn["gwhd_7d"] - burn["gwhd_ly"]
        out.append((abs(d) / 150, "bullish" if d > 0 else "bearish",
                    f"German gas-fired output {burn['gw_7d']:.1f} GW (7d to {burn['last']:%d %b}) ≈ {burn['gwhd_7d']:,.0f} GWh/d of gas "
                    f"at {burn['eff']:.0%} efficiency, {_f(d, 0)} GWh/d vs last year."))
    return out
