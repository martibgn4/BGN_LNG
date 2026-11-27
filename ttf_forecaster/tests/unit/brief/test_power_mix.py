"""Power Mix Generation section (D-080): EEX contract rules, SMARD parsing, slots, pass-through, capacity, normals,
day-ahead attribution and outage-plan selection. Synthetic frames only."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ttf_forecaster.brief import power_mix as PM
from ttf_forecaster.brief.data import BriefData, brief_config
from ttf_forecaster.data import power_forwards as PF
from ttf_forecaster.data import smard

AS_OF = pd.Timestamp("2026-11-20 07:00", tz="UTC")


@pytest.fixture(scope="module")
def cfg() -> dict:
    return brief_config()


@pytest.fixture(scope="module")
def src() -> dict:
    return PF.source_config()


def _bundle(obs: pd.DataFrame, fc: pd.DataFrame | None = None, curves: dict | None = None) -> BriefData:
    return BriefData(as_of=AS_OF, curves=curves or {}, units={}, obs=obs,
                     forecasts=fc if fc is not None else pd.DataFrame(columns=["series_id", "issue_time", "valid_time", "value",
                                                                                "model", "member"]),
                     contracts=pd.DataFrame())


# ---- EEX contracts ----------------------------------------------------------------------------------------------

def test_period_bounds_and_windows() -> None:
    assert PF.period_bounds("W", "2026-W48") == (pd.Timestamp("2026-11-23"), pd.Timestamp("2026-11-30"))
    assert PF.period_bounds("Q", "2027Q1") == (pd.Timestamp("2027-01-01"), pd.Timestamp("2027-04-01"))
    assert PF.period_bounds("Y", "2027") == (pd.Timestamp("2027-01-01"), pd.Timestamp("2028-01-01"))
    assert PF.window_periods("M", pd.Timestamp("2026-11-20"), 1, 1) == ["2026-10", "2026-11", "2026-12"]
    assert PF.window_periods("W", pd.Timestamp("2026-11-20"), 0, 1) == ["2026-W47", "2026-W48"]


def test_candidate_ticker_forms(src: dict) -> None:
    c = PF.candidates(src, pd.Timestamp("2026-11-20"))
    t = set(c["ticker"])
    assert {"DETZ26 Comdty", "DETZ6 Comdty", "JXTF27 Comdty", "JXYF27 Comdty", "FAAF7 Comdty", "GER48W26 Comdty",
            "FIP48W26 Comdty"} <= t
    assert not any(x.startswith(("FPA", "FWC", "FWT", "KGW")) for x in t)  # never the ICE Endex copies


def test_resolve_keeps_one_eex_contract_per_period(src: dict) -> None:
    cands = PF.candidates(src, pd.Timestamp("2026-11-20"))
    cands = cands.loc[cands["period"].isin(["2026-12", "2016-12"]) | cands["ticker"].isin(["JXYF27 Comdty", "JXYF7 Comdty"])]
    ref = pd.DataFrame({
        "name": ["Phelix DE Base M Dec26", "Phelix DE Base M Dec26", "Phelix DE Base Y Jan27", "Old decade"],
        "last_tradeable_dt": ["2026-12-30", "2026-12-30", "2026-12-29", "2016-12-29"],
        "fut_cont_size": [744.0, 744.0, 8760.0, 8784.0],
        "fut_exch_name_long": ["European Energy Exchange"] * 4},
        index=["DETZ26 Comdty", "DETZ6 Comdty", "JXYF27 Comdty", "JXYF7 Comdty"])
    r = PF.resolve(cands, ref, src)
    de = r.loc[(r["product"] == "de_base") & (r["tenor"] == "M") & (r["period"] == "2026-12")].iloc[0]
    assert de["resolved"] and de["ticker"] == "DETZ26 Comdty"  # 2-digit form preferred
    y = r.loc[(r["product"] == "de_base") & (r["tenor"] == "Y") & (r["period"] == "2027")].iloc[0]
    assert y["resolved"] and y["ticker"] == "JXYF27 Comdty"   # JXYF7 points at 2017: rejected
    ice = PF.resolve(cands.loc[cands["ticker"] == "DETZ26 Comdty"],
                     ref.assign(fut_exch_name_long="ICE Endex"), src)
    assert not ice["resolved"].any()


def test_tidy_drops_unpublished_and_post_expiry_rows(src: dict) -> None:
    contracts = pd.DataFrame({"product": ["de_base"], "tenor": ["M"], "period": ["2026-12"],
                              "delivery_start": [pd.Timestamp("2026-12-01")], "delivery_end": [pd.Timestamp("2027-01-01")],
                              "ticker": ["DETZ26 Comdty"], "last_trade_date": [pd.Timestamp("2026-11-19")], "resolved": [True]})
    px = pd.DataFrame({"date": pd.to_datetime(["2026-11-18", "2026-11-19", "2026-11-20"]), "ticker": "DETZ26 Comdty",
                       "settle": [200.0, 205.0, 210.0]})
    now = pd.Timestamp("2026-11-19 12:00", tz="UTC")  # before the 19 Nov settle is public (18:30 Berlin)
    d = PF.tidy(px, contracts, src, now)
    assert d["trade_date"].tolist() == [pd.Timestamp("2026-11-18")]
    later = PF.tidy(px, contracts, src, pd.Timestamp("2026-11-21 12:00", tz="UTC"))
    assert later["trade_date"].max() == pd.Timestamp("2026-11-19")  # 20 Nov is after the last trade date
    merged = PF.merge_keep_existing(d.assign(settle=199.0), later)
    assert merged.loc[merged["trade_date"] == "2026-11-18", "settle"].iloc[0] == 199.0  # stored value kept
    assert len(merged) == 2


def test_smard_parse_and_overwrite() -> None:
    s = smard.parse_chunk({"series": [[1763593200000, 10.0], [1763596800000, None]]})
    assert len(s) == 1 and s.index[0] == pd.Timestamp("2025-11-19 23:00", tz="UTC")
    t = pd.Timestamp.now(tz="UTC").floor("h")
    old = pd.DataFrame({"series": ["price_de"], "utc_start": [t], "value": [1.0], "ingestion_time": [t - pd.Timedelta(hours=1)]})
    new = old.assign(value=2.0, ingestion_time=t)
    out = smard.merge_overwrite(old, new, keep_days=30)
    assert out["value"].tolist() == [2.0]


# ---- slots, pass-through, capacity, normals ---------------------------------------------------------------------

def test_slots_on_a_friday() -> None:
    t = pd.Timestamp("2026-11-20")
    assert PM.slot_period("W", 1, t) == "2026-W48"
    assert PM.slot_period("M", 1, t) == "2026-12"
    assert PM.slot_period("Q", 1, t) == "2027Q1"
    assert PM.slot_period("Y", 1, t) == "2027"
    assert [PM.contract_label(*x) for x in (("W", "2026-W48"), ("M", "2026-12"), ("Q", "2027Q1"), ("Y", "2027"))] == \
        ["Wk48-26", "Dec-26", "Q1-27", "Cal-27"]


def test_passthrough_recovers_slope() -> None:
    rng = np.random.default_rng(0)
    dc = rng.normal(0, 2, 200)
    ch = pd.DataFrame({"dp": 1.8 * dc + rng.normal(0, 0.5, 200), "dc": dc})
    beta, r2, n = PM.passthrough(ch)
    assert abs(beta - 1.8) < 0.05 and r2 > 0.9 and n == 200
    assert np.isnan(PM.passthrough(ch.iloc[:10])[0])


def test_capacity_interpolates_then_extrapolates_at_last_pace() -> None:
    pts = pd.Series([100.0, 110.0, 130.0], index=pd.to_datetime(["2023-12-31", "2024-12-31", "2025-12-31"]))
    cap = PM.capacity_daily(pts, pd.Timestamp("2026-12-31"))
    assert cap.loc["2024-12-31"] == 110.0
    assert abs(cap.loc["2025-07-02"] - 120.0) < 0.2
    assert abs(cap.loc["2026-12-31"] - 150.0) < 1e-9  # +20 GW/year continued


def test_load_factor_normal_scales_with_capacity() -> None:
    idx = pd.date_range("2021-01-01", "2025-12-31", freq="D")
    cap = pd.Series(np.linspace(50, 100, len(idx)), index=idx)
    gen = cap * 0.25
    norm = PM.lf_normal(gen, cap, [2021, 2022, 2023, 2024, 2025])
    assert np.allclose(norm["mean"].dropna(), 0.25)
    out = PM._on_days(norm, "mean", pd.Series(200.0, index=pd.date_range("2026-11-01", periods=5)),
                      pd.date_range("2026-11-01", periods=5))
    assert np.allclose(out, 50.0)


# ---- day-ahead attribution ---------------------------------------------------------------------------------------

def _attr_obs(n: int = 160) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    idx = pd.date_range(end="2026-11-20", periods=n, freq="D")
    load = 55_000 + rng.normal(0, 3000, n)
    wind = 15_000 + rng.normal(0, 6000, n)
    solar = 4_000 + rng.normal(0, 1000, n)
    ttf = 30 + rng.normal(0, 2, n)
    eua = pd.Series(70.0, index=idx)
    cost = (pd.Series(ttf, index=idx).shift(1) / 0.45 + eua * 0.202 / 0.45)
    rl = (load - wind - solar) / 1000
    price = 10 + 3.0 * rl + 1.0 * cost.to_numpy() + rng.normal(0, 1, n)
    obs = pd.DataFrame({"power.de.load_act_mw": load, "power.de.wind_onshore_gen_mw": wind * 0.8,
                        "power.de.gen_wind_off_mw": wind * 0.2, "power.de.solar_gen_mw": solar,
                        "price.ttf.da_eur_mwh": ttf, "price.eua.front_eur_t": eua.to_numpy()}, index=idx)
    # the store dates day-ahead indices by auction day: delivery D sits on D-1
    da = pd.Series(price, index=idx - pd.Timedelta(days=1), name="price.power_de.da_eur_mwh")
    return obs.join(da, how="outer")


def test_power_da_table_reports_delivery_days_and_converts_gb_at_auction_fx(cfg: dict) -> None:
    from ttf_forecaster.brief import analytics as A

    idx = pd.date_range("2026-10-01", "2026-11-19", freq="D")  # store dates = auction days
    obs = pd.DataFrame({"price.power_de.da_eur_mwh": 100.0, "price.power_gb.da_gbp_mwh": 80.0,
                        "fx.eurgbp.spot_gbp_per_eur": 0.8, "fx.eurusd.spot_usd_per_eur": 1.15}, index=idx)
    obs.loc["2026-11-19", "fx.eurgbp.spot_gbp_per_eur"] = 0.5  # auction-day FX applies to the next delivery day
    t = A.power_da(_bundle(obs), {**cfg, "power_da": ["de", "gb"]}).set_index("series")
    assert t.loc["DE", "last_date"] == pd.Timestamp("2026-11-20").date()
    assert t.loc["GB", "last"] == pytest.approx(160.0)


def test_day_ahead_is_shifted_to_delivery_day() -> None:
    obs = pd.DataFrame({"price.power_de.da_eur_mwh": [10.0, 20.0]}, index=pd.to_datetime(["2026-11-18", "2026-11-19"]))
    s = PM.da_series(_bundle(obs), "price.power_de.da_eur_mwh")
    assert s.index[-1] == pd.Timestamp("2026-11-20") and s.iloc[-1] == 20.0


def test_da_attribution_recovers_drivers(cfg: dict) -> None:
    b = _bundle(_attr_obs())
    a = PM.da_attribution(b, cfg, "DE")
    t = a["table"].set_index("driver")
    assert abs(t.loc["Residual load (load − wind − solar)", "coef"] - 3.0) < 0.1
    assert abs(t.loc["Gas-plant cost (TTF DA + CO2)", "coef"] - 1.0) < 0.15
    assert a["r2"] > 0.95 and a["source"].startswith("realised")
    assert abs(t["contribution"].sum() - a["change"]) < 1e-9  # contributions + unexplained = the price change


def test_da_attribution_uses_efor_before_the_auction_when_actuals_are_missing(cfg: dict) -> None:
    obs = _attr_obs()
    obs.loc[obs.index[-2:], ["power.de.load_act_mw", "power.de.wind_onshore_gen_mw"]] = np.nan
    rows = []
    for day, wind_mw in ((obs.index[-2], 10_000.0), (obs.index[-1], 20_000.0)):
        vt = pd.date_range(day, periods=24, freq="h", tz="Europe/Amsterdam").tz_convert("UTC")
        issue = PM.auction_cutoff(day) - pd.Timedelta(hours=6)
        for sid, val in (("efor.de.load_bbg_mw", 60_000.0), ("efor.de.wind_gen_bbg_mw", wind_mw), ("efor.de.solar_gen_bbg_mw", 0.0)):
            rows.append(pd.DataFrame({"series_id": sid, "issue_time": issue, "valid_time": vt, "value": val,
                                      "model": "EFOR_ECMWF", "member": "ens_mean"}))
            # a run issued after the auction must be ignored
            rows.append(pd.DataFrame({"series_id": sid, "issue_time": PM.auction_cutoff(day) + pd.Timedelta(hours=2),
                                      "valid_time": vt, "value": val * 5, "model": "EFOR_ECMWF", "member": "ens_mean"}))
    a = PM.da_attribution(_bundle(obs, pd.concat(rows, ignore_index=True)), cfg, "DE")
    t = a["table"].set_index("driver")
    assert a["source"].startswith("EFOR")
    assert abs(t.loc["Residual load (load − wind − solar)", "change"] - (-10.0)) < 1e-9


def test_plan_takes_latest_complete_snapshot() -> None:
    days = pd.date_range("2026-11-20", periods=3, freq="D", tz="UTC")
    rows = []
    for issue, v in ((pd.Timestamp("2026-11-12", tz="UTC"), 1000.0), (pd.Timestamp("2026-11-19", tz="UTC"), 2000.0)):
        for sid in ("power.de.outage_natural_gas_unavail_mw", "power.de.outage_other_gas_unavail_mw"):
            rows.append(pd.DataFrame({"series_id": sid, "issue_time": issue, "valid_time": days, "value": v}))
    rows.append(pd.DataFrame({"series_id": "power.de.outage_natural_gas_unavail_mw", "issue_time": pd.Timestamp("2026-11-20", tz="UTC"),
                              "valid_time": days, "value": 9.0}))  # incomplete snapshot (one component only)
    b = _bundle(pd.DataFrame(), pd.concat(rows, ignore_index=True))
    sids = ["power.de.outage_natural_gas_unavail_mw", "power.de.outage_other_gas_unavail_mw"]
    p, iss = PM.plan(b, sids)
    assert iss == pd.Timestamp("2026-11-19", tz="UTC") and (p == 4000.0).all()
    pw, iss_w = PM.plan(b, sids, iss - pd.Timedelta(days=6, hours=12))
    assert iss_w == pd.Timestamp("2026-11-12", tz="UTC") and (pw == 2000.0).all()


def test_cause_text_says_when_the_fit_does_not_explain_the_move() -> None:
    top = pd.Series({"driver": "Residual load (load − wind − solar)", "unit": "GW", "change": 5.4, "contribution": 24.0})
    assert PM.cause_text({"top": top, "change": 20.0, "explained": 18.0}).startswith("drivers account for +18")
    txt = PM.cause_text({"top": top, "change": -10.3, "explained": 27.1})
    assert "does not explain" in txt and "-37" in txt


def test_bilinear_is_exact_on_a_linear_grid() -> None:
    g = pd.DataFrame([(e, t, 10 + 0.5 * e + 2 * t) for e in (70.0, 90.0, 110.0) for t in (20, 30, 40, 50)],
                     columns=["eua", "ttf_cal", "cal_base"])
    assert abs(PM._bilinear(g, "cal_base", 33.0, 81.0) - (10 + 0.5 * 81 + 2 * 33)) < 1e-9
