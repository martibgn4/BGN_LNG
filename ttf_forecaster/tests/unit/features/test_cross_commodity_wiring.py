"""D-054 wiring of the cross_commodity family: names, session changes, PNX liquidity, grades,
NaN-not-zero, PIT lag and the leakage canary. SYNTHETIC data only."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ttf_forecaster.contracts.units import UnitError
from ttf_forecaster.data.base import MARKET_TZ, DataBundle
from ttf_forecaster.features import prices
from ttf_forecaster.pipelines.build_features import family_params, perturb_after

from .helpers import bundle, cross_curve, config, settle_origins

BASIS = ("NBP", "THE", "PEG", "PSV", "PVB", "VTP")


@pytest.fixture(scope="module")
def b() -> DataBundle:
    return bundle()


@pytest.fixture(scope="module")
def params() -> dict:
    return family_params(config(), "cross_commodity")


def _local(ts: str) -> pd.Timestamp:
    return pd.Timestamp(ts, tz=MARKET_TZ).tz_convert("UTC")


def _with_curves(b: DataBundle, curves: pd.DataFrame) -> DataBundle:
    return DataBundle(b.observations, b.forecasts, curves, b.contracts)


def _pnx_prep(values: list[float], start: str = "2022-03-01") -> pd.DataFrame:
    """One delivery month of PNX settles on consecutive sessions (prepared-curve layout)."""
    dates = pd.bdate_range(start, periods=len(values))
    avail = pd.DatetimeIndex(dates).tz_localize("Europe/Amsterdam").tz_convert("UTC") \
        + pd.Timedelta(hours=18)
    return pd.DataFrame({"date": dates, "month": pd.Timestamp("2022-04-01"),
                         "value": np.asarray(values, dtype=float),
                         "available_time": avail})


# ---- names and session changes ----------------------------------------------------------------

def test_columns_are_pre_registered_names(b: DataBundle, params: dict) -> None:
    f = prices.build_cross_commodity_features(b, settle_origins("2022-06-01", "2022-06-10"), params)
    names = set(f.columns)
    for base in ("jkm_minus_ttf_usd_mmbtu", "ttf_minus_hh_netback_usd_mmbtu"):
        assert f"cross_commodity__{base}" in names
        assert f"cross_commodity__{base}_chg5d" in names
    for hub in BASIS:
        assert f"cross_commodity__basis_{hub}_eur_mwh" in names
        assert f"cross_commodity__basis_{hub}_eur_mwh_chg5d" in names
    assert "cross_commodity__ttf_pct_brent" in names
    assert not any("hh_cost" in c or "minus_ttf_eur_mwh" in c for c in names)


def test_session_change_is_five_sessions_and_never_crosses_a_roll() -> None:
    x = np.arange(10, dtype=float)
    av = pd.Series(pd.date_range("2022-01-01", periods=10, freq="D", tz="UTC"))
    fm = pd.DatetimeIndex(["2022-02-01"] * 7 + ["2022-03-01"] * 3)
    chg, cav = prices.session_change(x, av, fm, 5)
    assert np.isnan(chg[:5]).all()
    assert chg[5] == pytest.approx(5.0) and chg[6] == pytest.approx(5.0)  # same front (Feb)
    assert np.isnan(chg[7:]).all()  # t-5 is February, t is March: a roll, not a change
    assert cav.iloc[9] == av.iloc[9]  # availability = later of the two rows


def test_chg5d_equals_level_difference_from_five_sessions_back(b: DataBundle,
                                                             params: dict) -> None:
    """Consecutive session origins: the change at origin i is the level at i minus the level at
    i-5 (same front month throughout the June window of the synthetic bundle)."""
    origins = settle_origins("2022-05-20", "2022-06-20")
    f = prices.build_cross_commodity_features(b, origins, params)
    lvl = f["cross_commodity__jkm_minus_ttf_usd_mmbtu"].to_numpy()
    chg = f["cross_commodity__jkm_minus_ttf_usd_mmbtu_chg5d"].to_numpy()
    ok = np.isfinite(chg[5:])
    assert ok.sum() > 10  # most sessions are on the same front
    np.testing.assert_allclose(chg[5:][ok], (lvl[5:] - lvl[:-5])[ok], rtol=0, atol=1e-9)


def test_same_date_pair_does_not_enter_its_own_origin(b: DataBundle, params: dict) -> None:
    """JKM closes after TTF: changing JKM of session 15 must not move the 15 June 19:00 origin,
    while changing session 14 does (PIT policy section 4, next-session rule)."""
    o = pd.DatetimeIndex([_local("2022-06-15 19:00")])
    base = prices.build_cross_commodity_features(b, o, params)
    curves = b.curves.copy()
    jkm = curves["hub"] == "JKM"
    sess = prices._local_naive(curves["trade_date"], curves["source_timezone"]).dt.normalize()
    same = jkm & (sess == pd.Timestamp("2022-06-15"))
    curves.loc[same, "value"] = curves.loc[same, "value"] * 3.0
    moved = prices.build_cross_commodity_features(_with_curves(b, curves), o, params)
    pd.testing.assert_frame_equal(base, moved)
    prev = jkm & (sess == pd.Timestamp("2022-06-14"))
    curves = b.curves.copy()
    curves.loc[prev, "value"] = curves.loc[prev, "value"] * 3.0
    moved_prev = prices.build_cross_commodity_features(_with_curves(b, curves), o, params)
    assert not np.allclose(base["cross_commodity__jkm_minus_ttf_usd_mmbtu"],
                           moved_prev["cross_commodity__jkm_minus_ttf_usd_mmbtu"])


# ---- NaN, not zero; grades; lag ---------------------------------------------------------------

def test_missing_jkm_gives_nan_not_zero(b: DataBundle, params: dict) -> None:
    curves = b.curves.loc[b.curves["hub"] != "JKM"]
    f = prices.build_cross_commodity_features(_with_curves(b, curves),
                                              settle_origins("2022-06-01", "2022-06-10"), params)
    for c in ("cross_commodity__jkm_minus_ttf_usd_mmbtu",
              "cross_commodity__jkm_minus_ttf_usd_mmbtu_chg5d"):
        assert f[c].isna().all()
    # unrelated columns are unaffected
    assert f["cross_commodity__ttf_minus_hh_netback_usd_mmbtu"].notna().any()


def test_grade_propagates_and_grade_c_is_excluded(b: DataBundle, params: dict) -> None:
    origins = settle_origins("2022-06-01", "2022-06-10")
    curves = b.curves.copy()
    jkm = curves["hub"] == "JKM"
    curves.loc[jkm, "pit_grade"] = "B"
    f = prices.build_cross_commodity_features(_with_curves(b, curves), origins, params)
    grades = f.attrs["pit_grade"]
    assert grades["cross_commodity__jkm_minus_ttf_usd_mmbtu"] == "B"
    assert grades["cross_commodity__jkm_minus_ttf_usd_mmbtu_chg5d"] == "B"
    assert grades["cross_commodity__ttf_minus_hh_netback_usd_mmbtu"] == "A"

    curves.loc[jkm, "pit_grade"] = "C"
    g = prices.build_cross_commodity_features(_with_curves(b, curves), origins, params)
    assert g["cross_commodity__jkm_minus_ttf_usd_mmbtu"].isna().all()


# ---- PNX liquidity rule -----------------------------------------------------------------------

def test_run_flags_mask_every_session_of_a_run_of_five() -> None:
    v = np.array([1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 3], dtype=float)
    flagged, confirm = prices.pnx_run_flags(v, 5)
    # eq (equal to previous): sessions 1..5 form a run of 5; sessions 7..9 a run of 3 (not flagged)
    assert flagged.tolist() == [False] * 1 + [True] * 5 + [False] * 5
    assert confirm[1:6].tolist() == [5] * 5  # identifiable at the 5th equal session


def test_run_of_four_is_not_flagged() -> None:
    flagged, _ = prices.pnx_run_flags(np.array([1, 1, 1, 1, 1, 2], dtype=float), 5)
    assert not flagged.any()


def test_threshold_and_run_applied_to_settles() -> None:
    prep = _pnx_prep([0.3, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 5.0, 0.5])
    out = prices.apply_pnx_liquidity(prep, min_eur_mwh=0.5, max_identical=5)
    out = out.set_index("date")["value"]
    assert np.isnan(out.iloc[0])  # below 0.5 EUR/MWh
    assert out.iloc[1] == 4.0  # first session of the level is not equal to its previous settle
    assert np.isnan(out.iloc[2:7]).all()  # sessions 2..6 each equal the previous one: run of 5
    assert out.iloc[7] == 5.0  # a new level breaks the run
    assert out.iloc[8] == 0.5  # exactly the threshold is kept


def test_run_rows_become_available_only_at_confirmation() -> None:
    prep = _pnx_prep([7.0] * 8)
    out = prices.apply_pnx_liquidity(prep, min_eur_mwh=0.5, max_identical=5)
    out = out.sort_values("date").reset_index(drop=True)
    confirm_avail = prep["available_time"].iloc[5]  # 5th equal-to-previous session (index 5)
    for i in range(1, 8):
        assert np.isnan(out["value"].iloc[i])
    for i in range(1, 6):  # not usable before the confirming session's publication
        assert out["available_time"].iloc[i] == confirm_avail
    for i in (6, 7):  # later sessions keep their own, later, availability
        assert out["available_time"].iloc[i] == prep["available_time"].iloc[i]
    assert out["available_time"].iloc[0] == prep["available_time"].iloc[0]


def test_constant_pnx_hub_is_nan_everywhere_and_varying_hub_is_not(b: DataBundle,
                                                                   params: dict) -> None:
    ttf = b.curves.loc[b.curves["hub"] == "TTF"]
    origins = settle_origins("2022-06-01", "2022-06-20")
    frozen = cross_curve(ttf, "PEG", "EUR/MWh", lambda v: v * 0.0 + 10.0, 0, "Europe/Amsterdam")
    varying = cross_curve(ttf, "PEG", "EUR/MWh", lambda v: v * 0.1 + 10.0, 0, "Europe/Amsterdam")
    cur_f = pd.concat([b.curves, frozen], ignore_index=True)
    cur_v = pd.concat([b.curves, varying], ignore_index=True)
    f = prices.build_cross_commodity_features(_with_curves(b, cur_f), origins, params)
    v = prices.build_cross_commodity_features(_with_curves(b, cur_v), origins, params)
    assert f["cross_commodity__basis_PEG_eur_mwh"].isna().all()
    assert v["cross_commodity__basis_PEG_eur_mwh"].notna().any()


def test_pnx_hub_quoted_in_other_unit_is_refused(b: DataBundle, params: dict) -> None:
    ttf = b.curves.loc[b.curves["hub"] == "TTF"]
    peg = cross_curve(ttf, "PEG", "USD/MMBtu", lambda v: v * 0.0 + 10.0, 0, "Europe/Amsterdam")
    cur = pd.concat([b.curves, peg], ignore_index=True)
    with pytest.raises(UnitError, match="PNX liquidity rule"):
        prices.build_cross_commodity_features(_with_curves(b, cur),
                                              settle_origins("2022-06-01", "2022-06-03"), params)


# ---- leakage canary ---------------------------------------------------------------------------

@pytest.mark.parametrize("mode", ["perturb", "drop"])
def test_leakage_canary_rows_published_after_origin(b: DataBundle, params: dict,
                                                    mode: str) -> None:
    rng = np.random.default_rng(7)
    for ts in ("2022-06-03 19:00", "2022-06-15 19:00", "2022-06-28 19:00"):
        o = pd.DatetimeIndex([_local(ts)])
        base = prices.build_cross_commodity_features(b, o, params)
        pert = perturb_after(b, o[0], mode, rng)
        changed = prices.build_cross_commodity_features(pert, o, params)
        pd.testing.assert_frame_equal(base, changed)
