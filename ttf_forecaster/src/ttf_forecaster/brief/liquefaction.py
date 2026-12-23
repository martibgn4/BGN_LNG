"""Global liquefaction capacity from the S&P Global (Platts) trains table: operating today, firm additions and pre-FID.

Definitions (stated in the brief):
* operating at month m: the train has started by m (start date on the chosen basis) and is not offline by m. Statuses that
  can be operating: Existing, Offline, Decommissioned (until their offline date) and the firm pipeline once started.
* firm pipeline: Under Construction, Commissioning, FID Reached. Pre-FID: Proposed (Stalled, Speculative, Canceled and
  Construction Suspended are excluded everywhere).
* basis: "estimated" = S&P's estimated start date, "announced" = the operator's announced date; a missing date falls back
  to the other one. Capacity is nameplate (mtpa); it does not reflect outages (e.g. Qatar in 2026).
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

FIRM = ("Under Construction", "Commissioning", "FID Reached")
PRE_FID = ("Proposed",)
OPERATED = ("Existing", "Offline", "Decommissioned")
COAST_SUFFIXES = (" Atlantic Coast", " Pacific Coast", " Gulf of Mexico", " Mediterranean Coast")
PROJECT_COUNTRY_FALLBACK = ("Brunei",)
GWHD_PER_MTPA = 1e6 * 15.2 / 1e3 / 365  # at 15.2 MWh/t (configs/brief.yaml lng_mwh_per_t): ~41.6 GWh/d per mtpa


def country(market: Any) -> str:
    m = str(market) if market is not None and market == market else "Unknown"
    for s in COAST_SUFFIXES:
        if m.endswith(s):
            m = m[: -len(s)]
    return {"US": "United States"}.get(m, m)


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["country"] = d["supplyMarket"].map(country)
    # Source gap: some projects carry no supplyMarket (Brunei LNG in the 2026-10-22 table). Fill from the project name
    # only when its first word is a country name.
    miss = d["supplyMarket"].isna()
    first = d["liquefactionProject"].astype(str).str.split().str[0]
    d.loc[miss & first.isin(PROJECT_COUNTRY_FALLBACK), "country"] = first[miss & first.isin(PROJECT_COUNTRY_FALLBACK)]
    d["start_est"] = d["estimatedStartDate"].fillna(d["announcedStartDate"])
    d["start_ann"] = d["announcedStartDate"].fillna(d["estimatedStartDate"])
    off = d["offlineDate"]
    gone = d["trainStatus"].isin(["Offline", "Decommissioned"]) & off.isna()
    d["off"] = off.where(~gone, d.get("statusModifiedDate"))  # offline with no date: from the status change
    d["slip_months"] = ((d["estimatedStartDate"] - d["announcedStartDate"]).dt.days / 30.44).round(0)
    return d.loc[d["capacity_mtpa"].notna()]


def _months(first: str, last: str) -> pd.DatetimeIndex:
    return pd.date_range(first, last, freq="MS")


def timeline(d: pd.DataFrame, basis: str = "est", first: str = "2016-01-01", last: str = "2032-12-01",
             statuses: tuple[str, ...] = OPERATED + FIRM) -> pd.DataFrame:
    """(month x country) operating capacity, mtpa."""
    months = _months(first, last)
    t = d.loc[d["trainStatus"].isin(statuses) & d[f"start_{basis}"].notna()]
    out = {}
    for c, g in t.groupby("country"):
        s = g[f"start_{basis}"].to_numpy("datetime64[ns]")
        o = g["off"].fillna(pd.Timestamp("2200-01-01")).to_numpy("datetime64[ns]")
        cap = g["capacity_mtpa"].to_numpy(float)
        mv = months.to_numpy("datetime64[ns]")[:, None]
        out[c] = ((s[None, :] <= mv) & (o[None, :] > mv)) @ cap
    return pd.DataFrame(out, index=months).fillna(0.0)


def summary(d: pd.DataFrame, today: pd.Timestamp) -> dict[str, float]:
    m0 = today.to_period("M").to_timestamp()
    op = timeline(d, "est", str(m0.date()), str(m0.date())).sum(axis=1).iloc[0]
    firm = d.loc[d["trainStatus"].isin(FIRM)]
    fut = firm.loc[firm["start_est"] > today]
    within = lambda k: float(fut.loc[fut["start_est"] <= today + pd.DateOffset(months=k), "capacity_mtpa"].sum())  # noqa: E731
    recent = d.loc[d["trainStatus"].isin(OPERATED + FIRM) & d["start_est"].between(today - pd.DateOffset(months=12), today),
                   "capacity_mtpa"].sum()
    return {"operating": float(op), "firm_total": float(firm["capacity_mtpa"].sum()), "add_12m": within(12),
            "add_24m": within(24), "add_36m": within(36),
            "firm_by_2030": float(fut.loc[fut["start_est"] <= pd.Timestamp("2030-12-31"), "capacity_mtpa"].sum()),
            "pre_fid": float(d.loc[d["trainStatus"].isin(PRE_FID), "capacity_mtpa"].sum()), "started_12m": float(recent)}


def by_country(d: pd.DataFrame, today: pd.Timestamp, top: int = 20) -> pd.DataFrame:
    m0 = today.to_period("M").to_timestamp()
    op = timeline(d, "est", str(m0.date()), str(m0.date())).iloc[0]
    firm = d.loc[d["trainStatus"].isin(FIRM) & (d["start_est"] > today)]
    rows = []
    for c in sorted(set(op.index[op > 0]) | set(firm["country"]) | set(d.loc[d["trainStatus"].isin(PRE_FID), "country"])):
        f = firm.loc[firm["country"] == c]
        rows.append({"country": c, "operating": float(op.get(c, 0.0)),
                     "add_12m": float(f.loc[f["start_est"] <= today + pd.DateOffset(months=12), "capacity_mtpa"].sum()),
                     "add_24m": float(f.loc[f["start_est"] <= today + pd.DateOffset(months=24), "capacity_mtpa"].sum()),
                     "firm_total": float(f["capacity_mtpa"].sum()),
                     "pre_fid": float(d.loc[(d["country"] == c) & d["trainStatus"].isin(PRE_FID), "capacity_mtpa"].sum())})
    out = pd.DataFrame(rows)
    tot = out["operating"].sum()
    out["share_pct"] = 100 * out["operating"] / tot if tot else np.nan
    out["operating_2030"] = out["operating"] + firm.loc[firm["start_est"] <= pd.Timestamp("2030-12-31")].groupby("country")[
        "capacity_mtpa"].sum().reindex(out["country"]).fillna(0.0).to_numpy()
    out = out.sort_values(["operating_2030", "operating"], ascending=False)
    head = out.head(top)
    rest = out.iloc[top:]
    if len(rest):
        other = rest.drop(columns="country").sum(numeric_only=True)
        head = pd.concat([head, pd.DataFrame([{"country": f"Other ({len(rest)})", **other.to_dict()}])], ignore_index=True)
    total = out.drop(columns="country").sum(numeric_only=True)
    return pd.concat([head, pd.DataFrame([{"country": "World", **total.to_dict()}])], ignore_index=True)


def upcoming(d: pd.DataFrame, today: pd.Timestamp, months: int = 36) -> pd.DataFrame:
    """Firm trains starting (S&P estimate or announced) in the next ``months`` months, by train."""
    end = today + pd.DateOffset(months=months)
    f = d.loc[d["trainStatus"].isin(FIRM) & ((d["start_est"].between(today, end)) | (d["start_ann"].between(today, end)))]
    f = f.sort_values("start_est")
    return pd.DataFrame({"train": f["liquefactionTrain"], "project": f["liquefactionProject"], "country": f["country"],
                         "capacity": f["capacity_mtpa"], "status": f["trainStatus"],
                         "start_est": f["estimatedStartDate"].dt.strftime("%b %Y"),
                         "start_ann": f["announcedStartDate"].dt.strftime("%b %Y"), "slip": f["slip_months"],
                         "fid": f["latestAnnouncedFinalInvestmentDecisionDate"].dt.strftime("%Y"),
                         "risk": f["riskFactorOverall"]}).reset_index(drop=True)


def recent_startups(d: pd.DataFrame, today: pd.Timestamp, months: int = 12) -> pd.DataFrame:
    r = d.loc[d["trainStatus"].isin(OPERATED + FIRM) & d["start_est"].between(today - pd.DateOffset(months=months), today)]
    r = r.sort_values("start_est", ascending=False)
    return pd.DataFrame({"train": r["liquefactionTrain"], "country": r["country"], "capacity": r["capacity_mtpa"],
                         "status": r["trainStatus"], "start_est": r["start_est"].dt.strftime("%b %Y")}).reset_index(drop=True)


def additions_by_year(d: pd.DataFrame, today: pd.Timestamp, last_year: int = 2032) -> pd.DataFrame:
    """Capacity starting each calendar year (mtpa): firm on S&P and announced dates, and pre-FID (S&P date)."""
    years = range(today.year, last_year + 1)
    firm, pre = d.loc[d["trainStatus"].isin(FIRM)], d.loc[d["trainStatus"].isin(PRE_FID)]
    rows = []
    for y in years:
        lo = max(pd.Timestamp(y, 1, 1), today) if y == today.year else pd.Timestamp(y, 1, 1)
        hi = pd.Timestamp(y, 12, 31)
        rows.append({"year": f"{y}" + (" (rest)" if y == today.year else ""),
                     "firm_est": float(firm.loc[firm["start_est"].between(lo, hi), "capacity_mtpa"].sum()),
                     "firm_ann": float(firm.loc[firm["start_ann"].between(lo, hi), "capacity_mtpa"].sum()),
                     "pre_fid": float(pre.loc[pre["start_est"].between(lo, hi), "capacity_mtpa"].sum())})
    return pd.DataFrame(rows)


# ---- Available capacity: nameplate minus declared route disruptions (configs/brief.yaml liquefaction.disruptions) ----

def disruption_overlay(nameplate: pd.DataFrame, exports_t_per_d: dict[str, pd.Series], spec: dict[str, Any],
                       today: pd.Timestamp) -> tuple[pd.DataFrame, dict[str, dict[str, float]]]:
    """``nameplate`` (month x country, mtpa) -> available capacity. For each affected country, months from ``start``: the
    month's mean observed exports annualised (t/d x 365 / 1e6), capped at nameplate; months after today: the trailing
    ``window_days`` rate, held flat until ``end`` (nameplate again from ``end``). Returns the frame and per-country detail."""
    out = nameplate.copy()
    detail: dict[str, dict[str, float]] = {}
    start = pd.Timestamp(spec["start"])
    end = pd.Timestamp(spec["end"]) if spec.get("end") else None
    win = int(spec.get("window_days", 30))
    m_start = start.to_period("M").to_timestamp()
    for c, s in exports_t_per_d.items():
        if c not in out.columns or s is None or s.dropna().empty:
            continue
        s = s.dropna()
        s = s.loc[s.index <= today]
        monthly = s.resample("MS").mean() * 365 / 1e6
        recent = float(s.iloc[-win:].mean() * 365 / 1e6) if len(s) else np.nan
        for mth in out.index:
            if mth < m_start or (end is not None and mth >= end):
                continue
            # completed months: that month's mean; the current month and beyond: the trailing-window rate (a partial
            # month of lumpy cargo data is too noisy, and the KPI and table must agree)
            obs = monthly.get(mth, np.nan) if mth < today.to_period("M").to_timestamp() else recent
            if mth == m_start:  # partial month: weight the pre-disruption days at nameplate
                pre = (start - mth).days / mth.days_in_month
                obs = pre * out.at[mth, c] + (1 - pre) * (s.loc[start:start + pd.offsets.MonthEnd(0)].mean() * 365 / 1e6)
            out.at[mth, c] = float(min(out.at[mth, c], obs)) if np.isfinite(obs) else out.at[mth, c]
        m0 = today.to_period("M").to_timestamp()
        detail[c] = {"nameplate": float(nameplate.at[m0, c]) if m0 in nameplate.index else np.nan, "available": recent,
                     "pre_disruption": float(s.loc[start - pd.Timedelta(days=90): start - pd.Timedelta(days=1)].mean() * 365 / 1e6)
                     if len(s.loc[: start]) else np.nan}
    return out, detail
