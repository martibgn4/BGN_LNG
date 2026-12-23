"""BOTAS seller's options pricer: variance, closed-form spread option and the Monte Carlo agree."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_P = Path(__file__).resolve().parents[1] / "deals" / "2026-12-02_botas-lt-des-turkey" / "options.py"
_spec = importlib.util.spec_from_file_location("botas_options", _P)
opt = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(opt)


def test_variance_flat_vol_is_sigma_squared_t():
    assert opt.variance(0, 2.0, 5.0, 0.3, 0.3, 1.0) == pytest.approx(0.09 * 2.0, rel=1e-9)


def test_variance_samuelson_between_long_and_front():
    v = opt.variance(0, 1.0, 1.0, 0.4, 0.15, 1.0)           # forward delivering at the decision date
    assert 0.15 ** 2 < v < 0.4 ** 2


def test_spread_call_matches_monte_carlo():
    fh, ft, sh, st, rho, a, c = 4.0, 9.0, 0.35, 0.40, 0.3, 1.15, 4.5
    rng = np.random.default_rng(1)
    z1 = rng.standard_normal(2_000_000)
    z2 = rho * z1 + np.sqrt(1 - rho ** 2) * rng.standard_normal(2_000_000)
    h = fh * np.exp(sh * z2 - sh ** 2 / 2)
    t = ft * np.exp(st * z1 - st ** 2 / 2)
    mc = np.maximum(a * h - t + c, 0).mean()
    assert opt.spread_call(fh, ft, sh, st, rho, a, 1.0, c) == pytest.approx(mc, rel=5e-3)


def test_spread_call_zero_vol_is_intrinsic():
    assert opt.spread_call(4.0, 9.0, 0.0, 0.0, 0.3, 1.15, 1.0, 4.5) == pytest.approx(max(1.15 * 4 - 9 + 4.5, 0))


def _toy(summer=True, vol=0.3):
    d = pd.DataFrame({"cy": [2032] * 3, "label": ["Apr", "Jun", "Aug"], "summer": [summer] * 3,
                      "h": [4.0, 4.1, 4.2], "ttf": [9.0, 8.8, 9.1], "disc": [-0.5] * 3, "cpi": [1.1] * 3,
                      "a": [1.15 * 0.99] * 3, "c0": [5.0 * 1.1 * 0.99] * 3,
                      "tr_un": [3.64] * 3, "tr_voy": [5.0] * 3, "nwe_un": [3.66] * 3, "nwe_voy": [4.5] * 3,
                      "q_up": [0.1] * 3, "q_dn": [0.3] * 3, "f": [0.01] * 3})
    for k in ("var_c_ttf", "var_c_h"):
        d[k] = vol ** 2 * 3.0
    for k in ("var_v_ttf", "var_v_h"):
        d[k] = vol ** 2 * 3.4
    d["m0"] = d.a * d.h + d.c0 - d.ttf - d.disc
    d["M0"] = d.tr_un * (d.a * d.h + d.c0) - d.tr_voy - d.nwe_un * (d.ttf + d.disc) + d.nwe_voy
    return d


def test_kept_volume_option_averages_to_closed_form():
    d = _toy()
    u, v, w = opt.mc_normals(400_000, np.random.default_rng(7))
    c = opt.lt_cancel(d, 0.3, u, v, w, 0, 0)
    cf = opt.volume_closed_form(d, 0.3).vol_total
    assert c["keep_mean"].sum() == pytest.approx(cf.sum(), rel=1e-2)
    assert c["cancel"] == 0.0 and c["n_cancel"] == 0.0


def test_cancellation_at_zero_vol_is_intrinsic():
    d = _toy(vol=1e-9)
    d["tr_voy"] = [5.0, 9.0, 8.0]                         # two cargoes worse at BOTAS than at NWE
    d["M0"] = d.tr_un * (d.a * d.h + d.c0) - d.tr_voy - d.nwe_un * (d.ttf + d.disc) + d.nwe_voy
    vi = opt.volume_closed_form(d, 0.3).vol_intr
    u, v, w = opt.gh_grid()
    for n in (1, 2, 3):
        c = opt.lt_cancel(d, 0.3, u, v, w, n, 0)
        i = opt.lt_intrinsic(d, vi, n, 0)
        assert c["cancel"] - c["lost_vol"] == pytest.approx(i["cancel_intr"] - i["lost_intr"], abs=1e-6)
        assert c["n_cancel"] == pytest.approx(i["sel"].sum())


def test_more_cancellations_never_worth_less():
    d = _toy()
    d["tr_voy"] = [5.0, 9.0, 8.0]
    u, v, w = opt.gh_grid()
    net = [(lambda c: c["cancel"] - c["lost_vol"])(opt.lt_cancel(d, 0.3, u, v, w, n, 0)) for n in (0, 1, 2, 3)]
    assert all(b >= a - 1e-12 for a, b in zip(net, net[1:])) and net[0] == 0.0


def test_select_top_caps_each_group():
    net = np.array([[3.0], [2.0], [-1.0], [5.0], [4.0]])
    sel = opt.select_top(net, [(np.array([1, 1, 1, 0, 0], bool), 3), (np.array([0, 0, 0, 1, 1], bool), 1)])[:, 0]
    assert sel.tolist() == [True, True, False, True, False]


def test_winter_cargoes_need_the_winter_allowance():
    d = _toy(summer=False)
    d["tr_voy"] = 30.0                                     # worse at BOTAS in most scenarios
    u, v, w = opt.gh_grid()
    assert opt.lt_cancel(d, 0.3, u, v, w, 3, 0)["n_cancel"] == 0.0
    c = opt.lt_cancel(d, 0.3, u, v, w, 3, 1)
    assert 0.5 < c["n_cancel"] <= 1.0 and c["p_any"] == pytest.approx(c["n_cancel"])   # never 2 winter cargoes


def test_covariance_matches_variance_and_integral():
    assert opt.covariance_cf(1.2, 2.0, 2.0, 0.4, 0.15, 1.0) == pytest.approx(opt.variance_cf(1.2, 2.0, 0.4, 0.15, 1.0))
    s = np.linspace(0, 1.2, 4001)
    num = np.trapezoid(opt.inst_vol(2.0 - s, 0.4, 0.15, 1.0) * opt.inst_vol(2.09 - s, 0.4, 0.15, 1.0), s)
    assert opt.covariance_cf(1.2, 2.0, 2.09, 0.4, 0.15, 1.0) == pytest.approx(num, rel=1e-6)


def _toy_mt(h2=True):
    sm, sn, rho = 0.35, 0.36, 0.99
    return pd.DataFrame({"h": [10.0], "h_next": [10.2], "h2": [h2], "ttf": [10.0], "disc": [-0.5],
                         "a": [0.9975], "c0": [-0.1 * 0.9975], "tr_un": [3.64], "tr_voy": [2.6], "nwe_un": [3.66],
                         "nwe_voy": [2.0], "q_up": [0.0], "q_dn": [0.0],
                         "var_v_h": [sm ** 2], "var_v_n": [sn ** 2], "cov_v_hn": [rho * sm * sn]})


def test_mt_intramonth_grid_and_monte_carlo_match_margrabe():
    d = _toy_mt()
    r = d.iloc[0]
    base = r.tr_un * (r.a * r.h + r.c0) - r.tr_voy - r.nwe_un * (r.ttf + r.disc) + r.nwe_voy
    sd = np.sqrt(r.var_v_h + r.var_v_n - 2 * r.cov_v_hn)
    exact = r.tr_un * r.a * opt.margrabe(r.h_next, r.h, sd)
    mc = opt.mt_cargo_values(d, *opt.mc_normals(1_000_000, np.random.default_rng(5))).EV.iloc[0] - base
    gh = opt.mt_cargo_values(d, *opt.gh_grid()).EV.iloc[0] - base
    assert mc == pytest.approx(exact, rel=1e-2)
    assert gh == pytest.approx(exact, rel=2e-2)
    no = opt.mt_cargo_values(_toy_mt(h2=False), *opt.gh_grid()).EV.iloc[0] - base
    assert no == pytest.approx(0.0, abs=1e-9)


def test_variance_closed_form_matches_integral():
    for t, T in ((1.2, 2.0), (1.2, 1.0), (0.5, 9.0)):
        assert opt.variance_cf(t, T, 0.4, 0.15, 1.0) == pytest.approx(opt.variance(0, t, T, 0.4, 0.15, 1.0), rel=1e-6)


@pytest.mark.parametrize("c", [6.5, -0.5, -3.0])           # K = disc - c below and above zero: both Kirk branches
def test_kirk_close_to_exact_spread_option(c):
    exact = opt.spread_call(4.0, 9.0, 0.35, 0.40, 0.3, 1.15, 1.0, c)
    assert opt.kirk_call(1.15 * 4.0, 9.0, -c, 0.35, 0.40, 0.3) == pytest.approx(exact, abs=0.01)


def test_extra_candidates_one_per_winter_month_using_its_last_cargo():
    d = pd.DataFrame({"cy": ["27/28"] * 5, "arrival": pd.to_datetime(
        ["2027-11-23", "2027-12-08", "2027-12-23", "2028-03-08", "2028-04-08"])})
    cand = opt.extra_candidates(d)
    assert [(m.month, i) for _, m, i in cand] == [(11, 0), (12, 2), (3, 3)]


def test_extra_cargo_value_at_least_intrinsic_and_zero_vol_equals_it():
    d = _toy_mt()
    for k in ("cy", "label", "arrival"):
        d[k] = {"cy": "27/28", "label": "Nov-27 H2", "arrival": pd.Timestamp("2027-11-23")}[k]
    meta = {"deal": "mt", "n_extra": 2}
    x = opt.extra_values(d, meta, *opt.gh_grid())
    assert x.EVp.iloc[0] >= max(x.V0.iloc[0], 0) - 1e-9
    d0 = d.assign(var_v_h=1e-12, var_v_n=1e-12, cov_v_hn=1e-12)
    x0 = opt.extra_values(d0, meta, *opt.gh_grid())
    assert x0.EVp.iloc[0] == pytest.approx(max(x0.V0.iloc[0], 0), abs=1e-6)
