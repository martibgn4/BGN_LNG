"""Offline tests for OilTankerTracker.prices and .grades (no Bloomberg)."""

import numpy as np
import pandas as pd
import pytest

from OilTankerTracker import config as C
from OilTankerTracker import grades as G
from OilTankerTracker import prices as P

IDX = pd.bdate_range("2026-09-01", "2026-12-14")
RNG = np.random.default_rng(0)


def walk(level, n=len(IDX), scale=0.5):
    return level + np.cumsum(RNG.normal(0, scale, n))


@pytest.fixture
def px():
    n = len(IDX)
    od = walk(80.0)
    df = pd.DataFrame({
        "dated": walk(90.0), "wti_m1": walk(78.0), "dubai": od + 1.0, "oman_dubai": od, "oman": od - 1.0,
        "wti_meh_diff": np.full(n, 0.8), "mars_wti": np.full(n, -3.9),
        "murban": walk(88.0),
        # formula grade: Oman/Dubai + an OSP that steps once a month
        "kuwait": od + np.where(IDX.month >= 11, -8.75, -6.75),
        "td3c": np.full(n, 146.0), "td22": np.full(n, 114.0), "td25": np.full(n, 76.0),
        "osp_al_asia": np.where(IDX.month == 12, -5.0, -2.0), "efs": np.full(n, 5.5),
    }, index=IDX)
    df.loc[df.index.month < 12, "osp_al_asia"] = np.nan
    df.loc[df.index == pd.Timestamp("2026-11-03"), "osp_al_asia"] = -2.0
    df.loc[df.index == pd.Timestamp("2026-12-01"), "osp_al_asia"] = -5.0
    return df


def test_derived_arbs(px):
    d = P.derived(px).iloc[-1]
    last = px.iloc[-1]
    meh = last["wti_m1"] + 0.8
    assert d["wti_meh"] == pytest.approx(meh)
    assert d["td3c_bbl"] == pytest.approx(146.0 / C.FREIGHT_BBL_PER_T["td3c"])
    assert d["arb_us_europe"] == pytest.approx(last["dated"] - (meh + 76.0 / C.FREIGHT_BBL_PER_T["td25"]))
    want = (last["dubai"] + 146 / C.FREIGHT_BBL_PER_T["td3c"]) - (meh + 114 / C.FREIGHT_BBL_PER_T["td22"])
    assert d["arb_us_asia_vs_dubai"] == pytest.approx(want)


def test_price_basis_detects_formula_grades(px):
    assert P.price_basis(px, "kuwait") == ("oman_dubai", "formula")
    assert P.price_basis(px, "murban")[1] == "market"
    assert P.price_basis(px, "oman")[1] == "formula"  # Oman/Dubai - 1: never compared with itself
    assert P.price_basis(px, "wti_midland") == ("dated", "market")


def test_grade_diffs_reports_basis(px):
    g = P.grade_diffs(px).set_index("Grade")
    assert g.loc["Kuwait Export", "Basis"] == "formula"
    assert g.loc["Kuwait Export", "Diff"] == pytest.approx(-8.75)
    assert g.loc["Kuwait Export", "vs"] == "Oman/Dubai"
    assert g.loc["Murban", "Basis"] == "market"


def test_osp_table_month_on_month(px):
    t = P.osp_table(px).set_index("OSP ($/bbl differential)")
    row = t.loc["Arab Light to Asia vs Oman/Dubai"]
    assert row["Month"] == "2026-12" and row["OSP"] == -5.0 and row["Previous"] == -2.0 and row["Change"] == -3.0


def test_landed_china_sorted_and_relative_to_dubai(px):
    t = P.landed_china(px)
    assert t["Landed"].is_monotonic_increasing
    dub = t[t["Crude"].str.startswith("Dubai")].iloc[0]
    assert dub["vs Dubai landed"] == pytest.approx(0.0)
    assert set(t["Basis"]) <= {"market", "formula", "benchmark"}


def test_weekly_arbs_vs_fixtures(px):
    fix = pd.DataFrame({
        "fixture_date": pd.to_datetime(["2026-12-08", "2026-12-09", "2026-12-10", "2026-12-01"]),
        "origin": ["USAC", "USAC", "West Africa", "Arabian Gulf"],
        "destination": ["UKC", "China", "East", "Japan"],
    })
    t = P.weekly_arbs_vs_fixtures(px, fix).set_index("Fixture week")
    w = t.loc["w/c 07-Dec"]
    assert (w["US to Europe"], w["US to East"], w["WAF to East"], w["All"]) == (1, 1, 1, 3)
    assert t.loc["w/c 30-Nov", "AG to East"] == 1
    assert w["EFS"] == pytest.approx(5.5)


# --- grades --------------------------------------------------------------------------

def test_grade_of_terminals():
    g = G.grade_of(pd.Series(["Ras Tanura", "Hound Point", "Kozmino", "Rotterdam", None]))
    assert g.tolist()[:3] == ["Arab Light/Medium (Gulf)", "Forties", "ESPO"]
    assert g.iloc[3] is np.nan or pd.isna(g.iloc[3])


def _snap():
    t0 = pd.Timestamp("2026-12-14 11:00", tz="UTC")
    rows = [
        # loaded at Hound Point (voyage known), heading to Rotterdam
        dict(imo=1, depart_port_name="Hound Point", dest="Rotterdam", dest_country="Netherlands"),
        # last port a bunker hub, no voyage, fixture says Arabian Gulf
        dict(imo=2, depart_port_name="Fujairah", dest="Ningbo", dest_country="China"),
        # last port a bunker hub, nothing else
        dict(imo=3, depart_port_name="Singapore", dest="FOR ORDERS", dest_country="Status"),
        # stale: left out
        dict(imo=4, depart_port_name="Kozmino", dest="Qingdao", dest_country="China", stale=True),
    ]
    df = pd.DataFrame(rows)
    df["stale"] = df["stale"].eq(True)
    df = df.assign(snapshot_time=t0, laden=True, cargo_product="Crude/Condensates", dwt=300000.0,
                   cargo_t=270000.0, vessel_type_4="Crude Oil Tanker", name="X", vessel_class="VLCC",
                   lat=20.0, lon=60.0, in_port=False, nav_status="", eta=t0, arrival_port_name=None,
                   last_seen=t0)
    return df


def _voy():
    t = pd.Timestamp("2026-12-10", tz="UTC")
    return pd.DataFrame({"imo": [1], "status": ["laden_at_sea"], "load_port": ["Hound Point"],
                         "load_country": ["United Kingdom"], "load_arrival": [t], "load_departure": [t],
                         "load_confidence": ["observed"], "cargo_product": ["Crude/Condensates"],
                         "cargo_t": [80000.0], "declared_dest_country": ["Netherlands"]})


def _fix():
    return pd.DataFrame({"imo": pd.array([2], dtype="Int64"), "loading_date": [pd.Timestamp("2026-11-20")],
                         "origin": ["Arabian Gulf"], "destination": ["China"], "charterer": ["Unipec"],
                         "size_class": ["VLCC"]})


def test_laden_crude_grade_fallbacks():
    lc = G.laden_crude(_snap(), _voy(), _fix()).set_index("imo")
    assert set(lc.index) == {1, 2, 3}
    assert lc.loc[1, "grade"] == "Forties"
    assert lc.loc[2, "grade"] == "Unknown grade (Arabian Gulf)"
    assert lc.loc[3, "grade"] == "Unknown grade, unknown origin"
    assert lc.loc[1, "dest_region"] == "UKC" and lc.loc[2, "dest_region"] == "China"
    assert lc.loc[3, "dest_region"] == "For orders / unknown"


def test_on_water_by_grade_totals():
    lc = G.laden_crude(_snap(), _voy(), _fix())
    t = G.on_water_by_grade(lc).set_index("Grade (mb on water)")
    assert t.loc["Total", "Total mb"] == pytest.approx(lc["mb"].sum())
    assert t.loc["Total", "Ships"] == 3
    assert t.index[0] == "Forties"  # known grades first


def test_exports_by_grade():
    asof = pd.Timestamp("2026-12-14", tz="UTC")
    e = G.exports_by_grade(_voy(), asof).set_index("Grade (loads, last 30 d)")
    assert e.loc["Forties", "Cargoes"] == 1 and e.loc["Forties", "Observed"] == 1
    assert e.loc["Forties", "kb/d"] == pytest.approx(80000 * G.CRUDE_BBL_PER_T / 30 / 1e3)
