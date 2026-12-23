"""BOTAS DES Türkiye: value of the Seller's options (trader, 09-Dec-26), on a standalone "Options" tab.

LT (2026 12 09 Botas LT DES.docx, trader 09-Dec-26):
  * Cargo Flexibility - each Contract Year the Seller may cancel up to 4 cargoes: at most 1 winter (Nov-Mar arrival)
    and 3 summer (Apr-Oct), nominated at the final ADP (15-Dec of the year before).
  * Contract Quantity - Seller nominates 3.5-3.8 TBtu 30 days before the window, +/-5% operational tolerance.
  * No intramonth pricing choice: CP = slope x HH(M-1) + constant x escalation.
MT (2026 12 09 BGN Botas Mid-Term Agreement 2027-2031.docx, trader 09-Dec-26):
  * The same volume option.
  * Intramonth: the H2 windows unload on the 31st or the 1st, so the sale is priced at TTF(M) or TTF(M+1) - x; the
    purchase (NWE-equivalent gas) stays at TTF(M). Locked 30 days before arrival, with the volume notice.
  * Cancellation: up to 4 cargoes per contract year, each nominated 30 days before its arrival.
Both (trader 09-Dec-26): the Seller may add up to 2 extra cargoes per winter (Nov-Mar, at most 1 a month), each
nominated 30 days before arrival, NWE-equivalent gas: value E[max(0, V)] of an extra cargo like the month's last one.

Gas not delivered to BOTAS is sold DES NWE at Gate (TTF + NWE discount). Lognormal forwards, Samuelson vol by time to
delivery, one factor per hub (LT: TTF and HH, corr input; MT: TTF(M) and TTF(M+1), corr input). Undiscounted.

  cargo margin vs NWE (M$)   M_i = CP_i (1-f) Q_TR,i - TR voyage_i - [DES NWE_i Q_NWE,i - NWE voyage_i]
  volume, cargo i (M$)       up_i max(0, m_i) + down_i max(0, -m_i) at window - 30 days, m_i = CP_i (1-f) - DES NWE_i
  LT cancellation, year y    at the ADP, in each scenario cancel the summer (max 3) and winter (max 1) cargoes whose
                             gain -M_i beats the volume option given up by the most (net > 0)
  MT, cargo i at its notice  V_i = M_i at the better sale month (H2 only) + volume payoff; cancellable: max(V_i, 0)

Two implementations of the same model:
  * Python checks: exact volume integral (Gauss-Hermite), Monte Carlo (200k antithetic paths) for the rest.
  * The live "Options" tab (write_live_tab): every cell a formula on Main / Cargoes / MarketData / its own inputs.
    Volume by Kirk's formula, intramonth by Margrabe, cancellation over a 16 x 16 Gauss-Hermite scenario grid,
    sensitivities as Excel data tables. price_live() is that method in Python; the CLI prints all three.

Run:  python LNGDesk/deals/2026-12-02_botas-lt-des-turkey/options.py --deal lt|mt WORKBOOK.xlsx [--out NEW.xlsx]
      With --out it copies WORKBOOK to NEW and writes the live "Options" tab (replacing any earlier one).
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
import yaml
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
INPUTS = {"lt": HERE / "inputs.yaml", "mt": HERE.parent / "2026-12-02_botas-mt-des-turkey" / "inputs.yaml"}
GH_NODES = 16          # Gauss-Hermite nodes per factor in the scenario grid (16 x 16 = 256)


# ---- volatility --------------------------------------------------------------------------------
def inst_vol(tau, front: float, long: float, lam: float):
    """Instantaneous vol of a forward with tau years to delivery (Samuelson)."""
    return long + (front - long) * np.exp(-np.maximum(tau, 0.0) / lam)


def variance(t0: float, t1: float, T: float, front: float, long: float, lam: float) -> float:
    """Integrated variance of ln F(T) between times t0 and t1 (years from valuation)."""
    if t1 <= t0:
        return 0.0
    s = np.linspace(t0, t1, 801)
    return float(np.trapezoid(inst_vol(T - s, front, long, lam) ** 2, s))


def variance_cf(t: float, T: float, front: float, long: float, lam: float) -> float:
    """Closed form of variance(0, t, T, ...): integral of (long + (front-long) e^-(T-s)/lam)^2 ds, front vol past T."""
    tt, dd = min(t, T), front - long
    return (long ** 2 * tt + 2 * long * dd * lam * (np.exp(-(T - tt) / lam) - np.exp(-T / lam))
            + dd ** 2 * lam / 2 * (np.exp(-2 * (T - tt) / lam) - np.exp(-2 * T / lam)) + front ** 2 * max(t - T, 0.0))


def covariance_cf(t: float, T1: float, T2: float, front: float, long: float, lam: float) -> float:
    """Integral from 0 to t of vol(T1 - s) vol(T2 - s) ds (instantaneous correlation 1), for t <= min(T1, T2)."""
    assert t <= min(T1, T2) + 1e-12, (t, T1, T2)
    dd = front - long
    return (long ** 2 * t + long * dd * lam * (np.exp(-(T1 - t) / lam) - np.exp(-T1 / lam))
            + long * dd * lam * (np.exp(-(T2 - t) / lam) - np.exp(-T2 / lam))
            + dd ** 2 * lam / 2 * (np.exp(-(T1 + T2 - 2 * t) / lam) - np.exp(-(T1 + T2) / lam)))


# ---- closed forms ------------------------------------------------------------------------------
_GH_X, _GH_W = np.polynomial.hermite_e.hermegauss(120)
_GH_W = _GH_W / _GH_W.sum()


def spread_call(fh, ft, sh, st, rho, a, b, c) -> float:
    """E[max(0, a H - b T + c)], H = fh exp(sh Zh - sh^2/2), T = ft exp(st Zt - st^2/2), corr(Zh, Zt) = rho.
    Black formula in H given Zt, Gauss-Hermite over Zt."""
    out = 0.0
    sc = sh * np.sqrt(max(1 - rho * rho, 0.0))
    for z, w in zip(_GH_X, _GH_W):
        k = b * ft * np.exp(st * z - st * st / 2) - c                # pay a H - k
        mh = a * fh * np.exp(rho * sh * z - rho * rho * sh * sh / 2)  # E[a H | Zt = z]
        if k <= 0:
            v = mh - k
        elif sc < 1e-12:
            v = max(mh - k, 0.0)
        else:
            d1 = (np.log(mh / k) + sc * sc / 2) / sc
            v = mh * norm.cdf(d1) - k * norm.cdf(d1 - sc)
        out += w * v
    return float(out)


def kirk_np(f1, f2, k: float, s1, s2, rho: float):
    """E[max(0, F1 - F2 - K)] (Kirk), vectorised over the forwards: K is moved onto one leg, which is treated as
    lognormal, then Margrabe. s1, s2 = total sd of ln F1, ln F2."""
    f1, f2 = np.asarray(f1, float), np.asarray(f2, float)
    if k <= 0:
        x1, x2, v1, v2 = f1 - k, f2, s1 * f1 / (f1 - k), s2 + 0 * f1
    else:
        x1, x2, v1, v2 = f1, f2 + k, s1 + 0 * f1, s2 * f2 / (f2 + k)
    sg = np.sqrt(np.maximum(v1 * v1 + v2 * v2 - 2 * rho * v1 * v2, 0.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        d1 = (np.log(x1 / x2) + sg * sg / 2) / sg
        v = x1 * norm.cdf(d1) - x2 * norm.cdf(d1 - sg)
    return np.where(sg < 1e-9, np.maximum(x1 - x2, 0.0), v)


def kirk_call(f1: float, f2: float, k: float, s1: float, s2: float, rho: float) -> float:
    return float(kirk_np(f1, f2, k, s1, s2, rho))


def margrabe(f1: float, f2: float, sd: float) -> float:
    """E[max(0, F1 - F2)], sd = total sd of ln(F1/F2)."""
    return kirk_call(f1, f2, 0.0, sd, 0.0, 0.0)


def gh_nodes(n: int = GH_NODES) -> tuple[np.ndarray, np.ndarray]:
    z, w = np.polynomial.hermite_e.hermegauss(n)
    return z, w / w.sum()


def gh_grid(n: int = GH_NODES) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(u, v, weight) over the n x n grid of independent standard normals, u = node i, v = node j."""
    z, wq = gh_nodes(n)
    u, v = (a.ravel() for a in np.meshgrid(z, z, indexing="ij"))
    return u, v, np.outer(wq, wq).ravel()


def mc_normals(paths: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(u, v, weight): independent standard normals, antithetic."""
    n = paths // 2
    u, v = rng.standard_normal(n), rng.standard_normal(n)
    return np.concatenate([u, -u]), np.concatenate([v, -v]), np.full(2 * n, 1.0 / (2 * n))


# ---- data from the workbook --------------------------------------------------------------------
def load_workbook_data(path: Path, deal: str) -> tuple[pd.DataFrame, dict]:
    """Per-cargo table (base port) in a common layout for the LT and MT workbooks, from cached values."""
    wb = openpyxl.load_workbook(path, data_only=True)
    wc = wb["Cargoes"]
    heads: dict[str, list[int]] = {}
    for c in range(1, wc.max_column + 1):
        h = wc.cell(5, c).value
        if h:
            heads.setdefault(str(h), []).append(c)

    def col(prefix):
        exact = prefix.startswith("=")                       # "=Header" matches the whole header only
        hit = sorted({c for h, cs in heads.items() if (h == prefix[1:] if exact else h.startswith(prefix)) for c in cs})
        assert len(hit) == 1, (prefix, hit)
        return hit[0]

    def ref(n):
        sheet, r = wb.defined_names[n].attr_text.split("!")
        return wb[sheet.strip("'")][r.replace("$", "")]

    first = next(r for r in range(5, 12) if wc.cell(r, 1).value == 1)
    if deal == "lt":
        keys = {"cy": "Contract year", "label": "Cargo", "arrival": "Arrival TR", "month_m": "Unloading month",
                "nwe_month": "NWE price month", "ttf": "TTF NWE month", "disc": "NWE disc", "cpi": "HH const escalation",
                "h": "HH month prior", "nwe_un": "NWE unload", "nwe_voy": "NWE charter+fuel", "fair_fob": "FAIR FOB",
                "tr_un": "TR base unload", "tr_cost": "TR base FOB + voyage", "ins": "Insurance to BOTAS per cargo"}
    else:
        keys = {"cy": "Contract year", "label": "=Window", "arrival": "Arrival TR", "month_m": "Month M (TTF)",
                "nwe_month": "NWE price month", "ttf": "TTF NWE month", "disc": "NWE disc", "h": "TTF Month M",
                "nwe_un": "NWE unload", "nwe_ch": "NWE charter", "nwe_fu": "NWE fuel", "nwe_po": "NWE ports",
                "tr_un": "TR base unload", "tr_ch": "TR base charter", "tr_fu": "TR base fuel", "tr_po": "TR base ports"}
    cols = {k: col(v) for k, v in keys.items()}
    rows = []
    for r in range(first, wc.max_row + 1):
        if wc.cell(r, 1).value is None:
            break
        rows.append({k: wc.cell(r, c).value for k, c in cols.items()})
    df = pd.DataFrame(rows)
    meta = {n: ref(n).value for n in ("qty", "vessel_m3", "fill_ratio", "conv", "pay_days", "fin_rate", "base_port")}
    meta["valuation"] = wb["Main"]["C4"].value
    meta["deal"] = deal
    if deal == "lt":
        meta |= {"hh_slope": ref("hh_slope").value, "hh_const": ref("hh_const").value}
        df["tr_voy"] = df.tr_cost - df.fair_fob * meta["qty"] - df.ins        # insurance excluded (paid anyway)
        df["h_month"] = [pd.Timestamp(m) - pd.offsets.MonthBegin(1) for m in df.month_m]   # HH of month before
        df["summer"] = pd.to_datetime(df.arrival).dt.month.between(4, 10)
        df["h2"] = False
    else:
        meta["offer_x"] = ref("offer_x").value
        df["cpi"] = 1.0
        df["tr_voy"] = df.tr_ch + df.tr_fu + df.tr_po
        df["nwe_voy"] = df.nwe_ch + df.nwe_fu + df.nwe_po
        df["h_month"] = pd.to_datetime(df.month_m)
        df["summer"] = False
        df["h2"] = df.label.str.endswith("H2")
        curve = {pd.Timestamp(m[0].value): t[0].value for m, t in zip(ref("mkt_month"), ref("mkt_ttf"))
                 if m[0].value is not None}
        df["n_month"] = df.h_month + pd.offsets.MonthBegin(1)
        df["h_next"] = [curve[m] for m in df.n_month]
    df["arrival"] = pd.to_datetime(df.arrival)
    df["nwe_month"] = pd.to_datetime(df.nwe_month)
    return df, meta


# ---- pricing inputs ----------------------------------------------------------------------------
def set_cp(d: pd.DataFrame, meta: dict, level: float) -> pd.DataFrame:
    """CP (1-f) = a H + c0. LT: level = HH constant (2026 $) at the typed slope; MT: level = offer x."""
    d = d.copy()
    f = d.f.iloc[0]
    if meta["deal"] == "lt":
        d["a"] = meta["cp_slope"] * (1 - f)
        d["c0"] = level * d.cpi * (1 - f)
    else:
        d["a"] = 1 - f
        d["c0"] = -level * (1 - f)
    d["cp"] = (d.a * d.h + d.c0) / (1 - f)
    d["m0"] = d.a * d.h + d.c0 - d.ttf - d.disc
    d["M0"] = d.tr_un * (d.a * d.h + d.c0) - d.tr_voy - d.nwe_un * (d.ttf + d.disc) + d.nwe_voy
    return d


def prepare(df: pd.DataFrame, meta: dict, o: dict) -> pd.DataFrame:
    d = df.copy()
    val = pd.Timestamp(meta["valuation"])
    yrs = lambda ts: (pd.Timestamp(ts) - val).days / 365.0  # noqa: E731
    lt = meta["deal"] == "lt"
    d["f"] = meta["pay_days"] / 365 * meta["fin_rate"]
    lam, vt = o["vol_decay_years"], o["vol_ttf"]
    vh = o["vol_hh"] if lt else vt
    meta["rho"] = o["corr_ttf_hh"] if lt else o["corr_ttf_months"]
    meta["n_extra"] = o["extra_winter_cargoes"]
    if lt:
        meta["cp_slope"] = o["cp_hh_slope"] if o["cp_hh_slope"] is not None else meta["hh_slope"]
        meta["cp_level"] = o["cp_hh_constant"] if o["cp_hh_constant"] is not None else meta["hh_const"]
        meta["n_summer"], meta["n_winter"] = o["cancel_summer"], o["cancel_winter"]
        mo, dy = o["cancel_nomination"]
        d["t_cancel"] = [yrs(pd.Timestamp(int(cy) - 1, mo, dy)) for cy in d.cy]
    else:
        meta["cp_level"] = o["offer_x"] if o["offer_x"] is not None else meta["offer_x"]
        meta["n_cancel"], meta["rho_mm1"] = o["cancel_per_year"], o["corr_ttf_m_m1"]
        d["t_cancel"] = np.nan
    d["t_volume"] = [yrs(a - pd.Timedelta(days=o["volume_notice_days"])) for a in d.arrival]
    d["T_ttf"] = [yrs(m) for m in d.nwe_month]
    d["T_h"] = [yrs(m) for m in d.h_month]
    for hub, vv, T in (("ttf", vt, "T_ttf"), ("h", vh, "T_h")):
        d[f"var_v_{hub}"] = [variance(0, tv, tt, vv["front"], vv["long"], lam) for tv, tt in zip(d.t_volume, d[T])]
        d[f"var_c_{hub}"] = [variance(0, tc, tt, vv["front"], vv["long"], lam) if tc == tc else 0.0
                             for tc, tt in zip(d.t_cancel, d[T])]
    if not lt:                                   # TTF(M+1) for the intramonth choice, to the notice date
        d["T_n"] = [yrs(m) for m in d.n_month]
        d["var_v_n"] = [variance(0, tv, tn, vt["front"], vt["long"], lam) for tv, tn in zip(d.t_volume, d.T_n)]
        d["cov_v_hn"] = [meta["rho_mm1"] * covariance_cf(tv, th, tn, vt["front"], vt["long"], lam)
                         for tv, th, tn in zip(d.t_volume, d.T_h, d.T_n)]
    q = meta["qty"]
    lo = o["qty_min_tbtu"] * (1 - o["op_tolerance"])
    hi = o["qty_max_tbtu"] * (1 + o["op_tolerance"])
    ship_load = meta["vessel_m3"] * meta["fill_ratio"] * meta["conv"] / 1e6
    hi_un = np.minimum(hi, d.tr_un + (ship_load - q)) if o["ship_capped"] else hi   # same boil-off, fuller ship
    d["q_up"] = np.maximum(hi_un - d.tr_un, 0.0)
    d["q_dn"] = np.maximum(d.tr_un - lo, 0.0)
    d.attrs |= {"q_lo": lo, "q_hi": hi, "ship_load": ship_load}
    return set_cp(d, meta, meta["cp_level"])


# ---- volume option -----------------------------------------------------------------------------
def volume_values(d: pd.DataFrame, rho: float, exact: bool) -> pd.DataFrame:
    """Per cargo: intrinsic and total of the volume option (exact integral or Kirk, as the live tab)."""
    out = []
    for r in d.itertuples():
        sh, st = np.sqrt(r.var_v_h), np.sqrt(r.var_v_ttf)
        call = (spread_call(r.h, r.ttf, sh, st, rho, r.a, 1.0, r.c0 - r.disc) if exact
                else kirk_call(r.a * r.h, r.ttf, r.disc - r.c0, sh, st, rho))
        out.append({"vol_intr": r.q_up * max(r.m0, 0) + r.q_dn * max(-r.m0, 0),
                    "vol_total": r.q_up * call + r.q_dn * (call - r.m0)})      # parity: E[max(0, -m)] = call - m
    return pd.DataFrame(out, index=d.index)


def volume_closed_form(d: pd.DataFrame, rho: float) -> pd.DataFrame:
    return volume_values(d, rho, exact=True)


# ---- LT: cancellation at the ADP ---------------------------------------------------------------
def select_top(net: np.ndarray, groups: list[tuple[np.ndarray, int]]) -> np.ndarray:
    """net: (cargoes, scenarios). In each scenario pick, per group (cargo mask, max picks), the cargoes with the largest
    positive net. Returns a boolean array like net."""
    sel = np.zeros(net.shape, bool)
    for mask, n in groups:
        idx = np.flatnonzero(mask)
        if n <= 0 or idx.size == 0:
            continue
        sub = net[idx]
        rank = np.argsort(np.argsort(-sub, axis=0, kind="stable"), axis=0, kind="stable")
        sel[idx] = (rank < n) & (sub > 0)
    return sel


def lt_cancel(g: pd.DataFrame, rho: float, u: np.ndarray, v: np.ndarray, w: np.ndarray,
              n_summer: int, n_winter: int) -> dict:
    """One contract year at the ADP, scenarios u (TTF) and v (independent; HH = rho u + sqrt(1-rho^2) v), weights w.
    Each cargo: gain = margin at NWE - margin at BOTAS; keep = its volume option from the ADP on (Kirk on the
    scenario's forwards and the remaining sd); net = gain - keep. Cancel the summer / winter cargoes with the largest
    positive net, at most n_summer / n_winter."""
    zt, zh = u, rho * u + np.sqrt(max(1 - rho * rho, 0.0)) * v
    gain, keep = [], []
    for r in g.itertuples():
        st, sh = np.sqrt(r.var_c_ttf), np.sqrt(r.var_c_h)
        t1, ah1 = r.ttf * np.exp(st * zt - st * st / 2), r.a * r.h * np.exp(sh * zh - sh * sh / 2)
        gain.append(-(r.tr_un * (ah1 + r.c0) - r.tr_voy - r.nwe_un * (t1 + r.disc) + r.nwe_voy))
        s2t, s2h = np.sqrt(max(r.var_v_ttf - r.var_c_ttf, 0.0)), np.sqrt(max(r.var_v_h - r.var_c_h, 0.0))
        call = kirk_np(ah1, t1, r.disc - r.c0, s2h, s2t, rho)
        keep.append(r.q_up * call + r.q_dn * (call - (ah1 + r.c0 - t1 - r.disc)))
    gain, keep = np.array(gain), np.array(keep)
    su = g.summer.to_numpy(bool)
    sel = select_top(gain - keep, [(su, n_summer), (~su, n_winter)])
    e = lambda x: float((w * x).sum())  # noqa: E731
    return {"cancel": e((sel * gain).sum(0)), "lost_vol": e((sel * keep).sum(0)), "n_cancel": e(sel.sum(0)),
            "p_any": e(sel.any(0)), "keep_mean": (w * keep).sum(1)}


def lt_intrinsic(g: pd.DataFrame, vol_intr: pd.Series, n_summer: int, n_winter: int) -> dict:
    """The same rule at today's forwards: cancel where -M0 > volume intrinsic given up."""
    su = g.summer.to_numpy(bool)
    sel = select_top((-g.M0 - vol_intr).to_numpy()[:, None], [(su, n_summer), (~su, n_winter)])[:, 0]
    return {"cancel_intr": float((-g.M0)[sel].sum()), "lost_intr": float(vol_intr[sel].sum()), "sel": sel}


def lt_price(d: pd.DataFrame, meta: dict, o: dict, live: bool) -> tuple[pd.DataFrame, dict]:
    rho, ns, nw = meta["rho"], meta["n_summer"], meta["n_winter"]
    vol = volume_values(d, rho, exact=not live)
    rng = np.random.default_rng(o["seed"])
    yrs = []
    for cy, g in d.groupby("cy", sort=False):
        u, v, w = gh_grid() if live else mc_normals(o["paths"], rng)
        c = lt_cancel(g, rho, u, v, w, ns, nw)
        i = lt_intrinsic(g, vol.vol_intr[g.index], ns, nw)
        yrs.append({"cy": cy, "unload_tbtu": g.tr_un.sum(), "cancel_intr": i["cancel_intr"], "cancel": c["cancel"],
                    "vol_intr": vol.vol_intr[g.index].sum(), "vol": vol.vol_total[g.index].sum(),
                    "lost_intr": i["lost_intr"], "lost_vol": c["lost_vol"], "n_cancel": c["n_cancel"],
                    "p_any": c["p_any"], "keep_check": float(np.abs(c["keep_mean"] - vol.vol_total[g.index]).max())})
    y = pd.DataFrame(yrs).set_index("cy").join(extra_by_year(d, meta, o, live))
    y["intr"] = y.cancel_intr + y.vol_intr - y.lost_intr + y.extra_intr
    y["combined"] = y.cancel + y.vol - y.lost_vol + y.extra
    return y, _totals(y, d)


# ---- MT: intramonth pricing + cancellation at each notice ---------------------------------------
def mt_cargo_values(d: pd.DataFrame, u: np.ndarray, v: np.ndarray, w: np.ndarray) -> pd.DataFrame:
    """Per cargo, over scenarios at its notice date (u drives TTF(M), v the independent part of TTF(M+1)):
    V = margin vs NWE at the better sale month (H2 only; purchase stays TTF(M)) + the volume payoff.
    Returns E[V] and E[max(V, 0)] (cancel when V < 0)."""
    out = []
    for r in d.itertuples():
        sm, sn = np.sqrt(r.var_v_h), np.sqrt(r.var_v_n)
        reff = float(np.clip(r.cov_v_hn / (sm * sn), -1, 1)) if sm * sn > 0 else 1.0
        fm = r.h * np.exp(sm * u - sm * sm / 2)
        fn = r.h_next * np.exp(sn * (reff * u + np.sqrt(1 - reff * reff) * v) - sn * sn / 2)
        p = np.maximum(fm, fn) if r.h2 else fm
        nwe = r.ttf * fm / r.h + r.disc
        m = r.a * p + r.c0 - nwe
        val = r.tr_un * (r.a * p + r.c0) - r.tr_voy - r.nwe_un * nwe + r.nwe_voy \
            + r.q_up * np.maximum(m, 0) + r.q_dn * np.maximum(-m, 0)
        out.append({"EV": float((w * val).sum()), "EVp": float((w * np.maximum(val, 0)).sum())})
    return pd.DataFrame(out, index=d.index)


def mt_price(d: pd.DataFrame, meta: dict, o: dict, live: bool) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    vol = volume_values(d, meta["rho"], exact=not live)
    u, v, w = gh_grid() if live else mc_normals(o["paths"], np.random.default_rng(o["seed"]))
    c = d.join(vol).join(mt_cargo_values(d, u, v, w))
    sd_s = np.sqrt(np.maximum(c.var_v_h + c.var_v_n - 2 * c.cov_v_hn, 0))
    c["intra"] = [r.h2 * r.tr_un * r.a * margrabe(r.h_next, r.h, s) for r, s in zip(c.itertuples(), sd_s)]
    c["intra_intr"] = c.h2 * c.tr_un * c.a * np.maximum(c.h_next - c.h, 0)
    p0 = np.where(c.h2, np.maximum(c.h, c.h_next), c.h)
    m0b = c.a * p0 + c.c0 - c.ttf - c.disc
    c["V0"] = c.tr_un * (c.a * p0 + c.c0) - c.tr_voy - c.nwe_un * (c.ttf + c.disc) + c.nwe_voy \
        + c.q_up * np.maximum(m0b, 0) + c.q_dn * np.maximum(-m0b, 0)
    c["canc"] = c.EVp - c.EV
    c["rank"] = c.groupby("cy", sort=False).canc.rank(ascending=False, method="first")
    c["sel"] = c["rank"] <= meta["n_cancel"]
    c["cancel"] = c.sel * c.canc
    c["cancel_intr"] = c.sel * np.maximum(0, -c.V0)
    c["ovl"] = c.EV - c.M0 - c.vol_total - c.intra
    c["ovl_intr"] = c.V0 - c.M0 - c.vol_intr - c.intra_intr
    c = c.rename(columns={"vol_total": "vol", "canc": "cancel_nocap"})
    keys = ["vol_intr", "vol", "intra_intr", "intra", "ovl_intr", "ovl", "cancel_intr", "cancel", "cancel_nocap"]
    y = c.groupby("cy", sort=False)[keys].sum()
    y["unload_tbtu"] = c.groupby("cy", sort=False).tr_un.sum()
    y = y.join(extra_by_year(d, meta, o, live))
    y["intr"] = y.vol_intr + y.intra_intr + y.ovl_intr + y.cancel_intr + y.extra_intr
    y["combined"] = y.vol + y.intra + y.ovl + y.cancel + y.extra
    return y, _totals(y, d), c


# ---- both: extra winter cargoes -----------------------------------------------------------------
WINTER = (11, 12, 1, 2, 3)


def extra_candidates(d: pd.DataFrame) -> list[tuple]:
    """(contract year, month, template index): one candidate extra cargo per winter month of each contract year, a
    copy of the month's last cargo (MT: its H2 window, given the intramonth choice)."""
    out = []
    for cy, g in d.groupby("cy", sort=False):
        mon = g.arrival.dt.to_period("M")
        for p in dict.fromkeys(mon[g.arrival.dt.month.isin(WINTER)]):
            out.append((cy, p.to_timestamp(), g.index[mon == p][-1]))
    return out


def extra_values(d: pd.DataFrame, meta: dict, u: np.ndarray, v: np.ndarray, w: np.ndarray) -> pd.DataFrame:
    """Per candidate: V = value vs NWE of the extra cargo at its notice (margin + volume payoff; MT at the better of
    TTF(M) / TTF(M+1)); E[max(V,0)] and V0 = V at today's forwards."""
    cand = extra_candidates(d)
    t = d.loc[[i for _, _, i in cand]].reset_index(drop=True)
    if meta["deal"] == "mt":
        t["h2"] = True
        ev = mt_cargo_values(t, u, v, w).EVp.to_numpy()
        p0 = np.maximum(t.h, t.h_next)
    else:
        rho = meta["rho"]
        zh = rho * u + np.sqrt(max(1 - rho * rho, 0.0)) * v
        ev = []
        for r in t.itertuples():
            st, sh = np.sqrt(r.var_v_ttf), np.sqrt(r.var_v_h)
            t1, ah1 = r.ttf * np.exp(st * u - st * st / 2), r.a * r.h * np.exp(sh * zh - sh * sh / 2)
            m = ah1 + r.c0 - t1 - r.disc
            val = r.tr_un * (ah1 + r.c0) - r.tr_voy - r.nwe_un * (t1 + r.disc) + r.nwe_voy                 + r.q_up * np.maximum(m, 0) + r.q_dn * np.maximum(-m, 0)
            ev.append(float((w * np.maximum(val, 0)).sum()))
        p0 = t.h
    m0 = t.a * p0 + t.c0 - t.ttf - t.disc
    v0 = t.tr_un * (t.a * p0 + t.c0) - t.tr_voy - t.nwe_un * (t.ttf + t.disc) + t.nwe_voy         + t.q_up * np.maximum(m0, 0) + t.q_dn * np.maximum(-m0, 0)
    x = pd.DataFrame({"cy": [c for c, _, _ in cand], "month": [m for _, m, _ in cand],
                      "template": [t_ for _, _, t_ in cand], "label": t.label, "EVp": ev, "V0": v0})
    x["rank"] = x.groupby("cy", sort=False).EVp.rank(ascending=False, method="first")
    x["sel"] = x["rank"] <= meta["n_extra"]
    x["extra"] = x.sel * x.EVp
    x["extra_intr"] = x.sel * np.maximum(x.V0, 0)
    return x


def extra_by_year(d: pd.DataFrame, meta: dict, o: dict, live: bool) -> pd.DataFrame:
    """The 2 extras per year are the 2 candidates worth most, chosen today (a lower bound); no cap = upper bound."""
    u, v, w = gh_grid() if live else mc_normals(o["paths"], np.random.default_rng(o["seed"] + 1))
    x = extra_values(d, meta, u, v, w)
    y = x.groupby("cy", sort=False)[["extra_intr", "extra"]].sum()
    y["extra_nocap"] = x.groupby("cy", sort=False).EVp.sum()
    return y


def _totals(y: pd.DataFrame, d: pd.DataFrame) -> dict:
    tot = {k: float(y[k].sum()) for k in y.columns if y[k].dtype.kind == "f"}
    tot["unload_tbtu"] = float(d.tr_un.sum())
    tot["per_mmbtu"] = {k: v / tot["unload_tbtu"] for k, v in tot.items() if k != "unload_tbtu"}
    tot["level_equiv"] = tot["combined"] / ((d.cpi * d.tr_un).sum() * (1 - d.f.iloc[0]))   # LT: HH const; MT: x
    return tot


def price(d: pd.DataFrame, meta: dict, o: dict, live: bool = False) -> dict:
    """Totals (M$). live=False: exact volume + Monte Carlo (checks); live=True: the tab's Kirk + Gauss-Hermite."""
    if meta["deal"] == "lt":
        return lt_price(d, meta, o, live)[1]
    return mt_price(d, meta, o, live)[1]


def price_live(d: pd.DataFrame, meta: dict, o: dict) -> dict:
    return price(d, meta, o, live=True)


# ---- live Excel tab ----------------------------------------------------------------------------
SRC_HEADS = {
    "lt": {"cy": "Contract year", "label": "=Cargo", "arr": "Arrival TR", "umon": "Unloading month",
           "tmon": "NWE price month", "ttf": "TTF NWE month", "disc": "=NWE disc", "cpi": "HH const escalation",
           "h": "HH month prior", "nweun": "NWE unload", "nwevoy": "NWE charter+fuel", "fob": "FAIR FOB",
           "trun": "TR base unload", "trcost": "TR base FOB + voyage", "ins": "Insurance to BOTAS per cargo"},
    "mt": {"cy": "Contract year", "label": "=Window", "arr": "Arrival TR", "hmon": "Month M (TTF)",
           "tmon": "NWE price month", "h": "TTF Month M", "ttf": "TTF NWE month", "disc": "NWE disc",
           "nweun": "NWE unload", "nwe_ch": "NWE charter", "nwe_fu": "NWE fuel", "nwe_po": "NWE ports",
           "trun": "TR base unload", "tr_ch": "TR base charter", "tr_fu": "TR base fuel", "tr_po": "TR base ports"},
}
_SD = ("SQRT({lo}^2*MIN({t},{T})+2*{lo}*({fr}-{lo})*opt_lam*(EXP(-({T}-MIN({t},{T}))/opt_lam)-EXP(-{T}/opt_lam))"
       "+({fr}-{lo})^2*opt_lam/2*(EXP(-2*({T}-MIN({t},{T}))/opt_lam)-EXP(-2*{T}/opt_lam))+{fr}^2*MAX({t}-{T},0))")
_COV = ("=opt_rho_mm1*(opt_ttf_long^2*{t}+opt_ttf_long*(opt_ttf_front-opt_ttf_long)*opt_lam*(EXP(-({T1}-{t})/opt_lam)"
        "-EXP(-{T1}/opt_lam))+opt_ttf_long*(opt_ttf_front-opt_ttf_long)*opt_lam*(EXP(-({T2}-{t})/opt_lam)"
        "-EXP(-{T2}/opt_lam))+(opt_ttf_front-opt_ttf_long)^2*opt_lam/2*(EXP(-({T1}+{T2}-2*{t})/opt_lam)"
        "-EXP(-({T1}+{T2})/opt_lam)))")
_MARGRABE = ("IF({sig}<1E-9,MAX({X1}-{X2},0),{X1}*NORM.S.DIST((LN({X1}/{X2})+{sig}^2/2)/{sig},TRUE)"
             "-{X2}*NORM.S.DIST((LN({X1}/{X2})-{sig}^2/2)/{sig},TRUE))")


def _sd(t, T, hub):
    return "=" + _SD.format(t="{" + t + "}", T="{" + T + "}", fr=f"opt_{hub}_front", lo=f"opt_{hub}_long")


def cargo_columns(deal: str) -> list[tuple[str, str, str | None, str]]:
    """(key, header, number format, formula). {key} = this row's cell of that column, {R_key} = the whole column,
    {num} = this row's #, {s_key} = Cargoes cell, {PR} / {GV} = MT grid probabilities / this cargo's value column."""
    lt = deal == "lt"
    hub_h, nm_h = ("hh", "HH") if lt else ("ttf", "TTF(M)")
    c = [("cy", "Contract year", None, "={s_cy}"),
         ("label", "Cargo", None, "={s_label}"),
         ("arr", "Arrival TR", "dd-mmm-yy", "={s_arr}")]
    if lt:
        c.append(("summer", "Summer (Apr-Oct arrival)", "0", "=IF(AND(MONTH({arr})>=4,MONTH({arr})<=10),1,0)"))
    c += [("tmon", "TTF month of NWE sale", "mmm-yy", "={s_tmon}"),
          ("ttf", "TTF fwd $/MMBtu", "0.000", "={s_ttf}"),
          ("disc", "NWE disc $/MMBtu", "0.000", "={s_disc}"),
          ("hmon", "HH month (M-1)" if lt else "TTF month M (BOTAS)", "mmm-yy",
           "=EDATE({s_umon},-1)" if lt else "={s_hmon}"),
          ("h", f"{nm_h} fwd $/MMBtu", "0.000", "={s_h}")]
    if lt:
        c.append(("cpi", "HH const escalation", "0.0000", "={s_cpi}"))
    c += [("trun", "TR unload TBtu", "0.000", "={s_trun}"),
          ("trvoy", "TR voyage + ports M$ (excl. FOB, insurance)", "0.000",
           "={s_trcost}-{s_fob}*qty-{s_ins}" if lt else "={s_tr_ch}+{s_tr_fu}+{s_tr_po}"),
          ("nweun", "NWE unload TBtu", "0.000", "={s_nweun}"),
          ("nwevoy", "NWE voyage + ports M$", "0.000", "={s_nwevoy}" if lt else "={s_nwe_ch}+{s_nwe_fu}+{s_nwe_po}"),
          ("cp", "BOTAS CP $/MMBtu", "0.000", "=opt_slope*{h}+opt_const*{cpi}" if lt else "={h}-opt_const"),
          ("a", "a = slope x (1-f)" if lt else "a = 1-f", "0.0000", "=opt_slope*(1-opt_f)" if lt else "=1-opt_f"),
          ("c0", "c = const x esc x (1-f)" if lt else "c = -x (1-f)", "0.0000",
           "=opt_const*{cpi}*(1-opt_f)" if lt else "=-opt_const*(1-opt_f)"),
          ("m0", "m today = CP(1-f) - DES NWE $/MMBtu", "0.000", "={a}*{h}+{c0}-{ttf}-{disc}"),
          ("M0", "M today = cargo margin vs NWE M$", "0.000",
           "={trun}*({a}*{h}+{c0})-{trvoy}-{nweun}*({ttf}+{disc})+{nwevoy}")]
    if lt:
        c.append(("tadp", "Years to ADP (cancel)", "0.000",
                  "=(DATE({cy}-1,opt_cancel_month,opt_cancel_day)-opt_val)/365"))
    c += [("tvol", "Years to volume (and MT cancel) notice" if not lt else "Years to volume decision", "0.000",
           "=({arr}-opt_notice-opt_val)/365"),
          ("Tt", "Years to TTF month", "0.000", "=({tmon}-opt_val)/365"),
          ("Th", f"Years to {nm_h} month", "0.000", "=({hmon}-opt_val)/365")]
    if lt:
        c += [("sdt_adp", "TTF sd to ADP", "0.0000", _sd("tadp", "Tt", "ttf")),
              ("sdh_adp", "HH sd to ADP", "0.0000", _sd("tadp", "Th", "hh"))]
    c += [("sdt_vol", "TTF sd to volume", "0.0000", _sd("tvol", "Tt", "ttf")),
          ("sdh_vol", f"{nm_h} sd to volume", "0.0000", _sd("tvol", "Th", hub_h))]
    if lt:
        c += [("sdt_rem", "TTF sd ADP -> volume", "0.0000", "=SQRT(MAX({sdt_vol}^2-{sdt_adp}^2,0))"),
              ("sdh_rem", "HH sd ADP -> volume", "0.0000", "=SQRT(MAX({sdh_vol}^2-{sdh_adp}^2,0))")]
    c += [("volt", "TTF vol to volume (annual)", "0.0%", "={sdt_vol}/SQRT({tvol})"),
          ("volh", f"{nm_h} vol to volume (annual)", "0.0%", "={sdh_vol}/SQRT({tvol})"),
          ("qup", "Up TBtu (to max / full ship)", "0.000",
           "=MAX(MIN(opt_qhi,{trun}+IF(opt_shipcap=1,opt_shipload-qty,1E9))-{trun},0)"),
          ("qdn", "Down TBtu (to min)", "0.000", "=MAX({trun}-opt_qlo,0)"),
          ("K", "Kirk K = disc - c", "0.000", "={disc}-{c0}"),
          ("X1", "Kirk X1 = BOTAS leg", "0.000", "=IF({K}<=0,{a}*{h}-{K},{a}*{h})"),
          ("X2", "Kirk X2 = TTF leg", "0.000", "=IF({K}<=0,{ttf},{ttf}+{K})"),
          ("v1", "sd of X1", "0.0000", "=IF({K}<=0,{sdh_vol}*{a}*{h}/{X1},{sdh_vol})"),
          ("v2", "sd of X2", "0.0000", "=IF({K}<=0,{sdt_vol},{sdt_vol}*{ttf}/{X2})"),
          ("sig", "sd of X1/X2", "0.0000", "=SQRT(MAX({v1}^2+{v2}^2-2*opt_rho*{v1}*{v2},0))"),
          ("call", "E[max(m,0)] $/MMBtu", "0.0000", "=" + _MARGRABE),
          ("put", "E[max(-m,0)] $/MMBtu (= call - m)", "0.0000", "={call}-{m0}"),
          ("vintr", "Volume intrinsic M$", "0.000", "={qup}*MAX({m0},0)+{qdn}*MAX(-{m0},0)"),
          ("vtot", "Volume total M$", "0.000", "={qup}*{call}+{qdn}*{put}"),
          ("vextr", "Volume extrinsic M$", "0.000", "={vtot}-{vintr}")]
    if lt:
        rk = ('=COUNTIFS({R_cy},{cy},{R_summer},{summer},{R_nint},">"&{nint})'
              '+COUNTIFS({R_cy},{cy},{R_summer},{summer},{R_nint},{nint},{R_num},"<"&{num})+1')
        c += [("nint", "Cancel gain net of volume given up, today M$ (= -M - volume intrinsic)", "0.000",
               "=-{M0}-{vintr}"),
              ("rk", "Rank in its year and season", "0", rk),
              ("sel", "Cancelled at today's forwards (1/0)", "0",
               "=IF(AND({nint}>0,{rk}<=IF({summer}=1,opt_ncan_s,opt_ncan_w)),1,0)"),
              ("cgI", "Cancel gain intrinsic M$", "0.000", "={sel}*-{M0}"),
              ("lI", "Volume given up, intrinsic M$", "0.000", "={sel}*{vintr}")]
    else:
        mg = _MARGRABE.format(X1="{hN}", X2="{h}", sig="{sigS}")
        rk = ('=COUNTIFS({R_cy},{cy},{R_canc},">"&{canc})+COUNTIFS({R_cy},{cy},{R_canc},{canc},{R_num},"<"&{num})+1')
        c += [("h2", "H2 window: sale at TTF(M) or TTF(M+1) (1/0)", "0", '=IF(RIGHT({label},2)="H2",1,0)'),
              ("nmon", "TTF month M+1", "mmm-yy", "=EDATE({hmon},1)"),
              ("hN", "TTF(M+1) fwd $/MMBtu (MarketData)", "0.000", "=INDEX(mkt_ttf,MATCH({nmon},mkt_month,0))"),
              ("TN", "Years to TTF month M+1", "0.000", "=({nmon}-opt_val)/365"),
              ("sdN", "TTF(M+1) sd to notice", "0.0000", _sd("tvol", "TN", "ttf")),
              ("cov", "Cov of ln TTF(M), ln TTF(M+1) to notice", "0.0000",
               _COV.format(t="{tvol}", T1="{Th}", T2="{TN}")),
              ("reff", "Corr TTF(M) / TTF(M+1) to notice", "0.0000", "={cov}/({sdh_vol}*{sdN})"),
              ("sigS", "sd of ln TTF(M+1)/TTF(M)", "0.0000", "=SQRT(MAX({sdh_vol}^2+{sdN}^2-2*{cov},0))"),
              ("ical", "Intramonth E[max(TTF(M+1)-TTF(M),0)] $/MMBtu (Margrabe)", "0.0000", "={h2}*" + mg),
              ("iintr", "Intramonth intrinsic M$", "0.000", "={h2}*{trun}*{a}*MAX({hN}-{h},0)"),
              ("itot", "Intramonth total M$", "0.000", "={trun}*{a}*{ical}"),
              ("P0", "Best sale index today $/MMBtu", "0.000", "=IF({h2}=1,MAX({h},{hN}),{h})"),
              ("m0b", "m at the best month today $/MMBtu", "0.000", "={a}*{P0}+{c0}-{ttf}-{disc}"),
              ("V0", "Cargo value vs NWE today (best month + volume) M$", "0.000",
               "={trun}*({a}*{P0}+{c0})-{trvoy}-{nweun}*({ttf}+{disc})+{nwevoy}+{qup}*MAX({m0b},0)"
               "+{qdn}*MAX(-{m0b},0)"),
              ("EV", "E[cargo value at notice] M$ (scenario grid)", "0.000", "=SUMPRODUCT({PR},{GV})"),
              ("EVp", "E[max(value,0)] M$ (cancel if < 0)", "0.000", "=SUMPRODUCT({PR},({GV}>0)*{GV})"),
              ("canc", "Cancellation option M$ = E[max(-value,0)]", "0.000", "={EVp}-{EV}"),
              ("rk", "Rank in its contract year", "0", rk),
              ("sel", "One of the cancellable cargoes (1/0)", "0", "=IF({rk}<=opt_ncan,1,0)"),
              ("cintr", "Cancellation intrinsic M$", "0.000", "={sel}*MAX(0,-{V0})"),
              ("ctot", "Cancellation total M$", "0.000", "={sel}*{canc}"),
              ("ovI", "Overlap volume x intramonth, intrinsic M$", "0.000", "={V0}-{M0}-{vintr}-{iintr}"),
              ("ovT", "Overlap volume x intramonth, total M$", "0.000", "={EV}-{M0}-{vtot}-{itot}"),
              ("allT", "All options M$", "0.000", "={EV}-{M0}+{ctot}")]
    return c


def input_rows(deal: str, o: dict) -> list[tuple]:
    """(name, label, value or formula, format, typed input?, note)."""
    lt = deal == "lt"
    r = [("opt_val", "Valuation date (market data)", "=Main!$C$4", "dd-mmm-yy", False, "Main")]
    if lt:
        r += [("opt_slope", "BOTAS CP slope on HH", "=hh_slope", "0.00%", False, "linked to Main (type over to test)"),
              ("opt_const", "BOTAS CP constant (2026 $)", "=hh_const", "0.000", False,
               "linked to Main; the sensitivity table replaces it")]
    else:
        r += [("opt_const", "BOTAS CP x in TTF(M) - x", "=offer_x", "0.000", False,
               "linked to Main; the sensitivity table replaces it")]
    r += [("opt_f", "Finance on the sale (pay days/365 x rate)", "=pay_days/365*fin_rate", "0.0000", False, "Main"),
          ("opt_ttf_front", "TTF vol, front", o["vol_ttf"]["front"], "0%", True, "trader 09-Dec-26"),
          ("opt_ttf_long", "TTF vol, long", o["vol_ttf"]["long"], "0%", True, "trader 09-Dec-26")]
    if lt:
        r += [("opt_hh_front", "HH vol, front", o["vol_hh"]["front"], "0%", True, "trader 09-Dec-26"),
              ("opt_hh_long", "HH vol, long", o["vol_hh"]["long"], "0%", True, "trader 09-Dec-26")]
    r += [("opt_lam", "Vol decay time, years", o["vol_decay_years"], "0.00", True,
           "DEFAULT. vol = long + (front - long) x EXP(-years to delivery / decay)"),
          ("opt_rho", "Correlation TTF - HH" if lt else "Correlation TTF(M) - TTF(NWE month)",
           o["corr_ttf_hh"] if lt else o["corr_ttf_months"], "0.00", True,
           "trader 09-Dec-26" if lt else "same contract here (NWE month = M): 1")]
    if lt:
        r += [("opt_cancel_month", "Cancellation nomination, month", o["cancel_nomination"][0], "0", True,
               "ADP deadline 15-Dec of the year before"),
              ("opt_cancel_day", "Cancellation nomination, day", o["cancel_nomination"][1], "0", True, ""),
              ("opt_ncan_s", "Cancellable summer cargoes per contract year", o["cancel_summer"], "0", True,
               "trader 09-Dec-26: 4 / year, at most 1 winter, the rest summer"),
              ("opt_ncan_w", "Cancellable winter cargoes per contract year", o["cancel_winter"], "0", True,
               "trader 09-Dec-26 (winter = Nov-Mar arrival)")]
    else:
        r += [("opt_rho_mm1", "Correlation TTF(M) - TTF(M+1) (intramonth)", o["corr_ttf_m_m1"], "0.000", True,
               "trader 09-Dec-26 (DeliveryOptionModel calibration 29-Sep-26: Nov/Dec-27 0.994, Dec-27/Jan-28 "
               "0.998; Nov/Dec 2022 was 0.914)"),
              ("opt_ncan", "Cancellable cargoes per contract year", o["cancel_per_year"], "0", True,
               "trader 09-Dec-26: each nominated 30 days before its arrival")]
    r.append(("opt_nextra", "Extra winter cargoes per contract year (Seller's option)", o["extra_winter_cargoes"], "0",
              True, "trader 09-Dec-26: Nov-Mar, at most 1 a month, 30 days' notice, NWE-equivalent gas"))
    r += [("opt_notice", "Volume notice, days before arrival" if lt else
           "Notice (volume, sale month, cancel), days before arrival", o["volume_notice_days"], "0", True,
           "termsheet: 30 days"),
          ("opt_qmin", "Contract quantity min, TBtu", "=unl_min", "0.000", False, "Main"),
          ("opt_qmax", "Contract quantity max, TBtu", "=unl_max", "0.000", False, "Main"),
          ("opt_tol", "Operational tolerance", o["op_tolerance"], "0%", True, "termsheet +/-5%, Seller's option"),
          ("opt_qlo", "Min unload incl. tolerance, TBtu", "=opt_qmin*(1-opt_tol)", "0.000", False, ""),
          ("opt_qhi", "Max unload incl. tolerance, TBtu", "=opt_qmax*(1+opt_tol)", "0.000", False, ""),
          ("opt_shipcap", "Cap the upside at a full ship (1 = yes)", 1 if o["ship_capped"] else 0, "0", True,
           "trader 09-Dec-26"),
          ("opt_shipload", "Full ship load, TBtu", "=vessel_m3*fill_ratio*conv/1E6", "0.000", False,
           "Main: vessel x fill x conversion")]
    return r


def method_text(deal: str) -> list[str]:
    lt = deal == "lt"
    t = ["Gas not delivered to BOTAS is sold DES NWE at Gate (TTF + NWE discount), as in the NWE-netback case. So each "
         "option is a spread option between the BOTAS price and TTF. Forwards are lognormal.",
         "Vol by time to delivery (Samuelson): vol = long + (front - long) x EXP(-years to delivery / decay). The sd "
         "columns are the exact integral of vol^2 from today to the decision date.",
         "Volume, per cargo: 30 days before arrival go up to the max (capped at a full ship) if m = CP(1-f) - DES NWE "
         "> 0, else down to the min. Value = Up x E[max(m,0)] + Down x E[max(-m,0)].",
         "E[max(m,0)] by Kirk's formula: the constant (net of the NWE disc) is moved onto one leg, which is treated as "
         "lognormal, then Margrabe's exchange formula with sd^2 = v1^2 + v2^2 - 2 rho v1 v2. E[max(-m,0)] = "
         "E[max(m,0)] - m (put-call parity)."]
    if lt:
        t += ["Cancellation, per contract year, at the ADP (15-Dec of the year before): in each scenario, for each "
              "cargo, gain = margin at NWE - margin at BOTAS and keep = its volume option from the ADP on (Kirk again, "
              "on the scenario's forwards with the remaining sd). Cancel the summer cargoes (up to 3) and the winter "
              "cargo (up to 1) with the largest positive net = gain - keep.",
              "Value = probability-weighted over 256 joint TTF / HH scenarios at the ADP (16 x 16 Gauss-Hermite "
              "nodes, correlated by rho): the scenario table at the bottom of this tab. 'Volume given up' is the keep "
              "value of the cancelled cargoes; the volume line counts every cargo's volume option.",
              "Check (options.py): a 200,000-path Monte Carlo and the exact volume integral give the same total."]
    else:
        t += ["Intramonth, H2 windows only: unloading on the 31st or the 1st prices the sale at TTF(M) or TTF(M+1) "
              "- x; the purchase (NWE-equivalent gas) stays at TTF(M). The month is locked 30 days before arrival, "
              "when both are still trading: the Seller takes the higher one and hedges the M/M+1 spread then. Value = "
              "Margrabe on TTF(M+1) vs TTF(M), sd^2 = sdM^2 + sdM+1^2 - 2 cov (cov from the M/M+1 correlation).",
              "Cancellation: each cargo can be cancelled 30 days before arrival (up to 4 per contract year). In each "
              "of 256 scenarios at the notice (16 x 16 Gauss-Hermite: TTF(M), and the part of TTF(M+1) independent of "
              "it) the cargo's value vs NWE = margin at the better month + volume payoff; cancel if negative.",
              "The 4 cancellable cargoes per year are the 4 with the largest cancellation value, chosen today: a "
              "lower bound, as in a bad year the Seller could switch to others. The no-cap line (every cargo "
              "cancellable) is the upper bound.",
              "Overlap = E[value] - margin today - volume - intramonth: the volume decision uses the better month.",
              "Check (options.py): a 200,000-path Monte Carlo and the exact volume integral give the same total."]
    t.append("Extra winter cargoes: one candidate per winter month (Nov-Mar) of each contract year, a copy of that month's "
             "last cargo. At its notice (30 days before arrival) deliver it if its value vs NWE (margin" +
             (" at the better of TTF(M) / TTF(M+1)" if not lt else "") + " + volume payoff) is positive: value = "
             "E[max(value,0)] over the 256 scenarios. The 2 months per year worth most are counted, chosen today (a lower "
             "bound); the no-cap column counts all 5 (upper bound).")
    t.append("Intrinsic = payoff at today's forwards; extrinsic = total - intrinsic. Forwards from Cargoes / MarketData "
             "(Bloomberg settlements, then the S&P Global outlook).")
    return t


def caveat_text(deal: str) -> list[str]:
    if deal == "lt":
        return [
            "1. Cancellation: up to 4 cargoes per contract year, at most 1 winter (Nov-Mar arrival) and 3 summer "
            "(Apr-Oct), nominated once at the ADP (15-Dec of the year before). No intramonth pricing choice in the LT.",
            "2. A cancelled cargo is sold DES NWE at Gate at TTF + the NWE discount. The NWE discount and freight are "
            "held at today's curves (no vol), so value from their moves is not counted.",
            "3. Where the BOTAS margin is negative at today's forwards, most of the cancellation value is intrinsic: it "
            "says those cargoes lose money against NWE at the current HH constant, not that the option is rich.",
            "4. Vols: TTF 40% -> 15%, HH 30% -> 15% (trader); decay 1 year is a DEFAULT; TTF-HH correlation 0.30. One "
            "lognormal factor per hub, no smile.",
            "5. Insurance is paid on cancelled cargoes too; re-hedging and IM costs ignored; undiscounted; BOTAS "
            "credit and acceptance of the nominations not modelled.",
            "6. Extra winter cargoes: the Seller may add up to 2 per contract year (calendar year: Jan-Mar and Nov-Dec "
            "arrivals, at most 1 a month), each nominated 30 days before arrival, at the contract CP, sourced as "
            "NWE-equivalent gas; each is a copy of that month's last cargo.",
            "7. The 2 extra months per year are chosen today (a lower bound; the no-cap line is the upper bound). Most of "
            "the extra-cargo value is time value from up to 15 years of TTF / HH vol (long vol 15%, correlation 0.30): "
            "from 2036 an extra cargo loses money at today's forwards.",
        ]
    return [
        "1. Intramonth: only the 16 H2 windows (end of month) can unload on the 31st or the 1st, so the sale is priced "
        "at TTF(M) or TTF(M+1) - x while the purchase stays at TTF(M). The month is locked 30 days before arrival.",
        "2. The intramonth value rests on the TTF M/M+1 correlation (trader 0.99; 0.914 in Nov/Dec 2022) and on the "
        "front vol (trader 40%; listed TTF implied vols were 52-58% for these months in Sep-26): see the sensitivity.",
        "3. Cancellation: up to 4 cargoes per contract year, each 30 days before arrival. Valued on the 4 per year with "
        "the highest value, chosen today: a lower bound. The no-cap line is the upper bound.",
        "4. Outside the H2 choice a cancellation is worth almost exactly its intrinsic value: TTF(M) prices both the "
        "BOTAS sale and the NWE alternative, and the NWE discount and freight are held at today's curves (no vol).",
        "5. Arrival dates are Cargoes' assumed ones (H2 on the 23rd); the month-end window moves them by about a week: "
        "ignored. Insurance is paid on cancelled cargoes too; undiscounted.",
        "6. Extra winter cargoes: the Seller may add up to 2 per contract year (Nov-Mar, at most 1 a month), each "
        "nominated 30 days before arrival, with the same TTF(M) / TTF(M+1) choice as H2; each is a copy of that month's "
        "last cargo, NWE-equivalent gas, no extra insurance.",
        "7. The 2 extra months per year are chosen today (a lower bound; the no-cap line is the upper bound).",
    ]


def _has_errors(ws) -> bool:
    try:
        ws.used_range.api.SpecialCells(-4123, 16)
        return True
    except Exception:
        return False


def write_live_tab(src: Path, out: Path, deal: str, o: dict) -> dict:
    """Copy src to out and add an "Options" tab where every number is a formula on Main / Cargoes / its inputs."""
    import xlwings as xw
    from openpyxl.utils import get_column_letter as L
    assert not out.exists(), out
    lt = deal == "lt"
    df, _ = load_workbook_data(src, deal)
    wb_o = openpyxl.load_workbook(src, data_only=True)
    wc = wb_o["Cargoes"]
    heads: dict[str, list[int]] = {}
    for c in range(1, wc.max_column + 1):
        if wc.cell(5, c).value:
            heads.setdefault(str(wc.cell(5, c).value), []).append(c)

    def src_col(prefix):
        ex = prefix.startswith("=")
        hit = sorted({c for h, cs in heads.items() if (h == prefix[1:] if ex else h.startswith(prefix)) for c in cs})
        assert len(hit) == 1, (prefix, hit)
        return L(hit[0])

    S = {k: src_col(v) for k, v in SRC_HEADS[deal].items()}
    first = next(r for r in range(5, 12) if wc.cell(r, 1).value == 1)
    src_rows = list(range(first, first + len(df)))
    wb_o.close()

    shutil.copy2(src, out)
    NAVY, GREEN, ORANGE, YELLOW, BLUE = 0x602000, 0x476600, 0x00C0FF, 0x99FFFF, 0xF7EBDD   # BGR
    app = xw.App(visible=False, add_book=False)
    try:
        app.display_alerts = False
        book = app.books.open(str(out))
        app.api.Calculation = -4135                                # manual while writing
        if "Options" in [s.name for s in book.sheets]:
            book.sheets["Options"].delete()
        ws = book.sheets.add("Options", after=book.sheets[book.sheets.count - 1])
        ws.cells.api.Font.Name, ws.cells.api.Font.Size = "Aptos Narrow", 8

        def box(ref):
            for i in (7, 8, 9, 10, 11, 12):
                b = ws.range(ref).api.Borders(i)
                b.LineStyle, b.Weight, b.Color = 1, 2, 0x808080

        def put(ref, v, bold=False, fill=None, fmt=None, white=False, border=False, italic=False, size=None):
            rg = ws.range(ref)
            if isinstance(v, str) and v.startswith("="):
                rg.formula = v
            else:
                rg.value = v
            rg.api.Font.Bold, rg.api.Font.Italic = bold, italic
            if size:
                rg.api.Font.Size = size
            if white:
                rg.api.Font.Color = 0xFFFFFF
            if fill is not None:
                rg.api.Interior.Color = fill
            if fmt:
                rg.number_format = fmt
            if border:
                box(ref)

        def head(r, text, c1):
            ws.range(f"B{r}:{c1}{r}").api.Interior.Color = NAVY
            put(f"B{r}", text, bold=True, white=True, size=10)

        def style_heads(ref):
            rg = ws.range(ref)
            rg.api.Font.Bold, rg.api.Font.Color, rg.api.Interior.Color, rg.api.WrapText = True, 0xFFFFFF, GREEN, True
            rg.api.VerticalAlignment = -4108
            box(ref)

        def colheads(r, c0, heads_):
            c1 = L(ws.range(f"{c0}1").column + len(heads_) - 1)
            ws.range(f"{c0}{r}").value = heads_
            style_heads(f"{c0}{r}:{c1}{r}")
            ws.range(f"B{r}").row_height = 34

        def fset(top_left, grid_):
            """Write a 2-D list of formulas / values from top_left (xlwings needs the full range for .formula)."""
            ws.range(top_left).resize(len(grid_), len(grid_[0])).formula = grid_

        def name(nm, ref):
            for n in list(book.names):
                if n.name == nm:
                    n.delete()
            book.names.add(nm, f"=Options!{ref}")

        cols = cargo_columns(deal)
        years = list(dict.fromkeys(df.cy))
        n_c = len(df)
        inp = input_rows(deal, o)
        meth, cav = method_text(deal), caveat_text(deal)
        levels = o["sensitivity_hh_constants" if lt else "sensitivity_offer_x"]
        levels2 = [] if lt else o["sensitivity_corr_m_m1"]
        n_fin = 5 if lt else 6
        n_memo = 2
        cand = extra_candidates(df)
        n_x = len(cand)
        # ---- row plan
        R_FIN = 5
        R_TOT = R_FIN + 1 + n_fin
        R_CAV = R_TOT + 3 + n_memo
        R_SENS = R_CAV + len(cav) + 3
        R_SENS2 = R_SENS + len(levels) + 5
        R_INP = (R_SENS2 + len(levels2) + 5) if levels2 else R_SENS2
        R_METH = R_INP + len(inp) + 3
        R_YR = R_METH + len(meth) + 2
        R_CG = R_YR + len(years) + 5
        CG0 = R_CG + 2
        R_EX = CG0 + n_c + 3
        X0 = R_EX + 2
        XE = X0 + n_x - 1
        R_GH = XE + 4
        R_GR = R_GH + GH_NODES + 4
        G0 = R_GR + 3
        GE = G0 + GH_NODES ** 2 - 1
        PR = f"$G${G0}:$G${GE}"
        CL = {k: L(3 + j) for j, (k, *_) in enumerate(cols)}          # B = '#', cargo table from C
        rng = lambda k: f"${CL[k]}${CG0}:${CL[k]}${CG0 + n_c - 1}"   # noqa: E731
        R_num = f"$B${CG0}:$B${CG0 + n_c - 1}"
        gcol = lambda i: L(8 + 2 * n_c + i)                           # noqa: E731  MT: value column of cargo i
        # ---- title
        deal_name = "LONG-TERM (2032-41)" if lt else "MID-TERM (Nov-27 to Mar-31)"
        what = ("CANCELLATION (1 WINTER + 3 SUMMER / YEAR) + VOLUME + 2 EXTRA WINTER CARGOES" if lt
                else "VOLUME + INTRAMONTH (H2) + CANCELLATION (4 / YEAR) + 2 EXTRA WINTER CARGOES")
        put("B2", f"BOTAS {deal_name} DES TÜRKIYE - SELLER'S OPTIONS: {what}", bold=True, size=12)
        put("B3", "Every number on this tab is a formula on Main, Cargoes (base port), MarketData and the inputs below; "
                  "yellow cells are typed inputs, blue cells are links. Not fed into Main's pricing. Undiscounted, as "
                  "the rest of the workbook.", italic=True)
        # ---- inputs
        head(R_INP, "INPUTS (yellow = typed, blue = linked to Main)", "F")
        inp_row = {}
        for i, (nm, lab, v, fm, typed, note) in enumerate(inp):
            r = R_INP + 1 + i
            inp_row[nm] = r
            put(f"B{r}", lab, border=True)
            put(f"C{r}", v, bold=True, fill=YELLOW if typed else BLUE, fmt=fm, border=True)
            put(f"D{r}", note, italic=True)
            name(nm, f"$C${r}")
        # ---- method, caveats
        head(R_METH, "METHOD", "Q")
        for i, t in enumerate(meth):
            put(f"B{R_METH + 1 + i}", t, italic=True)
        head(R_CAV, "CAVEATS", "Q")
        for i, t in enumerate(cav):
            put(f"B{R_CAV + 1 + i}", t)
        # ---- cargo table
        head(R_CG, "BY CARGO (one row per Cargoes row, base port; m = BOTAS netback - DES NWE per MMBtu, "
                   "M = cargo margin vs NWE)", CL[cols[-1][0]])
        colheads(R_CG + 1, "B", ["#"] + [h for _, h, _, _ in cols])
        rows = []
        for i, r in enumerate(src_rows):
            rr = CG0 + i
            m = ({k: f"{CL[k]}{rr}" for k in CL} | {f"R_{k}": rng(k) for k in CL}
                 | {f"s_{k}": f"Cargoes!{v}{r}" for k, v in S.items()}
                 | {"num": f"B{rr}", "R_num": R_num, "PR": PR, "GV": f"${gcol(i)}${G0}:${gcol(i)}${GE}"})
            rows.append([i + 1] + [f.format(**m) for _, _, _, f in cols])
        fset(f"B{CG0}", rows)
        for k, _, fm, _ in cols:
            if fm:
                ws.range(f"{CL[k]}{CG0}:{CL[k]}{CG0 + n_c - 1}").number_format = fm
        box(f"B{CG0}:{CL[cols[-1][0]]}{CG0 + n_c - 1}")
        # ---- Gauss-Hermite nodes
        z, w = gh_nodes()
        head(R_GH, f"GAUSS-HERMITE NODES ({GH_NODES} per factor): standard normal values and their probabilities", "F")
        colheads(R_GH + 1, "B", ["#", "z", "weight"])
        ws.range(f"B{R_GH + 2}").value = [[i + 1, float(zz), float(ww)] for i, (zz, ww) in enumerate(zip(z, w))]
        ws.range(f"C{R_GH + 2}:D{R_GH + 1 + GH_NODES}").number_format = "0.000000"
        box(f"B{R_GH + 2}:D{R_GH + 1 + GH_NODES}")
        put(f"E{R_GH + 2}", f"=SUM(D{R_GH + 2}:D{R_GH + 1 + GH_NODES})", fmt="0.000000", italic=True)
        put(f"F{R_GH + 2}", "<- sum of weights", italic=True)
        zr = f"$C${R_GH + 2}:$C${R_GH + 1 + GH_NODES}"
        wr = f"$D${R_GH + 2}:$D${R_GH + 1 + GH_NODES}"
        n_s = GH_NODES ** 2
        sc = []
        for n in range(n_s):
            rr = G0 + n
            zh = (f"=opt_rho*INDEX({zr},C{rr})+SQRT(1-opt_rho^2)*INDEX({zr},D{rr})" if lt
                  else f"=INDEX({zr},D{rr})")
            sc.append([n + 1, n // GH_NODES + 1, n % GH_NODES + 1, f"=INDEX({zr},C{rr})", zh,
                       f"=INDEX({wr},C{rr})*INDEX({wr},D{rr})"])
        base = (["Scenario", "i", "j", "z TTF = node i", "z HH = rho z TTF + sqrt(1-rho^2) node j", "Probability"] if lt
                else ["Scenario", "i", "j", "z1 = node i (drives TTF(M))", "z2 = node j (TTF(M+1) part independent "
                      "of TTF(M))", "Probability"])
        col = 2 + len(base)
        hdr = []
        yagg = {}                                                  # LT: contract year -> aggregate column letters
        if lt:
            head(R_GR, "CANCELLATION SCENARIOS AT THE ADP DATE: each row is a joint TTF / HH move with its probability "
                       "(M$; gain = margin at NWE - margin at BOTAS, keep = volume option given up, net = gain - keep)",
                 "Q")
            put(f"B{R_GR + 1}", "Contract year ->", bold=True)
            blocks = [("aH", "a x HH at ADP"), ("T", "TTF at ADP"), ("gain", "gain"), ("sd", "Kirk sd"),
                      ("keep", "keep (volume)"), ("net", "net")]
            aggs = ["thr_s", "thr_w", "net", "gross", "lost", "ncan"]
            for cy in years:
                idx = [i for i in range(n_c) if df.cy[i] == cy]
                order = [i for i in idx if df.summer[i]] + [i for i in idx if not df.summer[i]]
                n_y, n_sum = len(order), sum(bool(df.summer[i]) for i in order)
                bc = {b: [L(col + j * n_y + q) for q in range(n_y)] for j, (b, _) in enumerate(blocks)}
                ac = {a: L(col + len(blocks) * n_y + j) for j, a in enumerate(aggs)}
                yagg[cy] = ac
                put(f"{L(col)}{R_GR + 1}", cy, bold=True, fmt="0")
                for b, lab in blocks:
                    hdr += [f'="{lab} | "&{CL["label"]}{CG0 + i}' for i in order]
                hdr += ["Summer threshold (n-th largest net)", "Winter threshold", "Net value of the cancellations",
                        "Gain of the cancelled cargoes", "Volume given up", "Cargoes cancelled"]
                for n in range(n_s):
                    rr = G0 + n
                    row_ = []
                    cells = {b: [f"{c_}{rr}" for c_ in bc[b]] for b in bc}
                    for q, i in enumerate(order):
                        c = {k: f"${CL[k]}${CG0 + i}" for k in CL}
                        row_.append(f"={c['a']}*{c['h']}*EXP({c['sdh_adp']}*$F{rr}-{c['sdh_adp']}^2/2)")
                    for q, i in enumerate(order):
                        c = {k: f"${CL[k]}${CG0 + i}" for k in CL}
                        row_.append(f"={c['ttf']}*EXP({c['sdt_adp']}*$E{rr}-{c['sdt_adp']}^2/2)")
                    for q, i in enumerate(order):
                        c = {k: f"${CL[k]}${CG0 + i}" for k in CL}
                        A, T = cells["aH"][q], cells["T"][q]
                        row_.append(f"=-({c['trun']}*({A}+{c['c0']})-{c['trvoy']}-{c['nweun']}*({T}+{c['disc']})"
                                    f"+{c['nwevoy']})")
                    for q, i in enumerate(order):
                        c = {k: f"${CL[k]}${CG0 + i}" for k in CL}
                        A, T, K = cells["aH"][q], cells["T"][q], c["K"]
                        v1 = f"IF({K}<=0,{c['sdh_rem']}*{A}/({A}-{K}),{c['sdh_rem']})"
                        v2 = f"IF({K}<=0,{c['sdt_rem']},{c['sdt_rem']}*{T}/({T}+{K}))"
                        row_.append(f"=SQRT(MAX({v1}^2+{v2}^2-2*opt_rho*{v1}*{v2},0))")
                    for q, i in enumerate(order):
                        c = {k: f"${CL[k]}${CG0 + i}" for k in CL}
                        A, T, K, sd = cells["aH"][q], cells["T"][q], c["K"], cells["sd"][q]
                        call = _MARGRABE.format(X1=f"IF({K}<=0,{A}-{K},{A})", X2=f"IF({K}<=0,{T},{T}+{K})", sig=sd)
                        row_.append(f"=({c['qup']}+{c['qdn']})*{call}-{c['qdn']}*({A}+{c['c0']}-{T}-{c['disc']})")
                    for q in range(n_y):
                        row_.append(f"={cells['gain'][q]}-{cells['keep'][q]}")
                    ns_rng = f"{bc['net'][0]}{rr}:{bc['net'][n_sum - 1]}{rr}" if n_sum else None
                    nw_rng = f"{bc['net'][n_sum]}{rr}:{bc['net'][-1]}{rr}" if n_y > n_sum else None
                    gs_rng = f"{bc['gain'][0]}{rr}:{bc['gain'][n_sum - 1]}{rr}" if n_sum else None
                    gw_rng = f"{bc['gain'][n_sum]}{rr}:{bc['gain'][-1]}{rr}" if n_y > n_sum else None
                    thr = lambda rg_, nn, k_: (f"=IF(opt_{k_}<=0,1E99,LARGE({rg_},MIN(opt_{k_},{nn})))"  # noqa: E731
                                               if rg_ else "=1E99")
                    ts, tw = f"{ac['thr_s']}{rr}", f"{ac['thr_w']}{rr}"
                    pick = lambda rg_, t_, x_: (f"SUMPRODUCT(({rg_}>0)*({rg_}>={t_})*{x_})" if rg_  # noqa: E731
                                                else "0")
                    row_ += [thr(ns_rng, n_sum, "ncan_s"), thr(nw_rng, n_y - n_sum, "ncan_w"),
                             f"={pick(ns_rng, ts, ns_rng)}+{pick(nw_rng, tw, nw_rng)}",
                             f"={pick(ns_rng, ts, gs_rng)}+{pick(nw_rng, tw, gw_rng)}",
                             f"={ac['gross']}{rr}-{ac['net']}{rr}",
                             f"={pick(ns_rng, ts, 1)}+{pick(nw_rng, tw, 1)}"]
                    sc[n] += row_
                col += len(blocks) * n_y + len(aggs)
        else:
            head(R_GR, "SCENARIOS AT EACH CARGO'S NOTICE (30 days before arrival): TTF(M) and TTF(M+1) per cargo, and "
                       "the cargo's value vs NWE at the better sale month incl. the volume payoff (M$; cancel if < 0)",
                 "Q")
            blocks = [("FM", "TTF(M)"), ("FN", "TTF(M+1) (= TTF(M) if not H2)"), ("V", "value vs NWE M$")]
            for j, (_, lab) in enumerate(blocks):
                put(f"{L(col + j * n_c)}{R_GR + 1}", lab, bold=True)
            for _, lab in blocks:
                hdr += [f'="{lab.split(" (")[0]} | "&{CL["label"]}{CG0 + i}' for i in range(n_c)]
            for n in range(n_s):
                rr = G0 + n
                row_ = []
                FM = [f"{L(col + i)}{rr}" for i in range(n_c)]
                FN = [f"{L(col + n_c + i)}{rr}" for i in range(n_c)]
                for i in range(n_c):
                    c = {k: f"${CL[k]}${CG0 + i}" for k in CL}
                    row_.append(f"={c['h']}*EXP({c['sdh_vol']}*$E{rr}-{c['sdh_vol']}^2/2)")
                for i in range(n_c):
                    c = {k: f"${CL[k]}${CG0 + i}" for k in CL}
                    row_.append(f"=IF({c['h2']}=1,{c['hN']}*EXP({c['sdN']}*({c['reff']}*$E{rr}+SQRT(MAX(1-"
                                f"{c['reff']}^2,0))*$F{rr})-{c['sdN']}^2/2),{FM[i]})")
                for i in range(n_c):
                    c = {k: f"${CL[k]}${CG0 + i}" for k in CL}
                    P = f"IF({c['h2']}=1,MAX({FM[i]},{FN[i]}),{FM[i]})"
                    nwe = f"({c['ttf']}*{FM[i]}/{c['h']}+{c['disc']})"
                    mm = f"({c['a']}*{P}+{c['c0']}-{nwe})"
                    row_.append(f"={c['trun']}*({c['a']}*{P}+{c['c0']})-{c['trvoy']}-{c['nweun']}*{nwe}"
                                f"+{c['nwevoy']}+{c['qup']}*MAX({mm},0)+{c['qdn']}*MAX(-{mm},0)")
                sc[n] += row_
            col += len(blocks) * n_c
            assert gcol(0) == L(8 + 2 * n_c)
        xb = col                                                   # extra winter cargoes: 3 blocks of n_x
        xV = lambda j: L(xb + 2 * n_x + j)  # noqa: E731
        xlab = ["TTF" if lt else "TTF(M)", "a x HH" if lt else "TTF(M+1)", "value vs NWE M$"]
        put(f"{L(xb)}{R_GR + 1}", "EXTRA WINTER CARGOES (one candidate per winter month) ->", bold=True)
        for lab in xlab:
            hdr += [f'="extra | {lab} | "&TEXT($D${X0 + j},"mmm-yy")' for j in range(n_x)]
        for n in range(n_s):
            rr = G0 + n
            A = [f"{L(xb + j)}{rr}" for j in range(n_x)]
            B = [f"{L(xb + n_x + j)}{rr}" for j in range(n_x)]
            row_ = []
            for j, (_, _, i) in enumerate(cand):
                c = {k: f"${CL[k]}${CG0 + i}" for k in CL}
                row_.append(f"={c['ttf']}*EXP({c['sdt_vol']}*$E{rr}-{c['sdt_vol']}^2/2)" if lt
                            else f"={c['h']}*EXP({c['sdh_vol']}*$E{rr}-{c['sdh_vol']}^2/2)")
            for j, (_, _, i) in enumerate(cand):
                c = {k: f"${CL[k]}${CG0 + i}" for k in CL}
                row_.append(f"={c['a']}*{c['h']}*EXP({c['sdh_vol']}*$F{rr}-{c['sdh_vol']}^2/2)" if lt
                            else f"={c['hN']}*EXP({c['sdN']}*({c['reff']}*$E{rr}+SQRT(MAX(1-{c['reff']}^2,0))*$F{rr})"
                                 f"-{c['sdN']}^2/2)")
            for j, (_, _, i) in enumerate(cand):
                c = {k: f"${CL[k]}${CG0 + i}" for k in CL}
                if lt:
                    sale, nwe = f"({B[j]}+{c['c0']})", f"({A[j]}+{c['disc']})"
                else:
                    sale, nwe = f"({c['a']}*MAX({A[j]},{B[j]})+{c['c0']})", f"({c['ttf']}*{A[j]}/{c['h']}+{c['disc']})"
                mm = f"({sale}-{nwe})"
                row_.append(f"={c['trun']}*{sale}-{c['trvoy']}-{c['nweun']}*{nwe}+{c['nwevoy']}"
                            f"+{c['qup']}*MAX({mm},0)+{c['qdn']}*MAX(-{mm},0)")
            sc[n] += row_
        col += 3 * n_x
        last = L(col - 1)
        colheads(R_GR + 2, "B", base)
        first_g = L(2 + len(base))
        fset(f"{first_g}{R_GR + 2}", [hdr])
        style_heads(f"{first_g}{R_GR + 2}:{last}{R_GR + 2}")
        fset(f"B{G0}", sc)
        ws.range(f"E{G0}:F{GE}").number_format = "0.0000"
        ws.range(f"G{G0}:G{GE}").number_format = "0.000000"
        ws.range(f"{first_g}{G0}:{last}{GE}").number_format = "0.000"
        box(f"B{G0}:{last}{GE}")
        ws.range(f"B{R_GR + 1}:{last}{R_GR + 1}").api.Interior.Color = BLUE
        # ---- extra winter cargoes: candidates
        head(R_EX, "EXTRA WINTER CARGOES (Seller's option, up to 2 per contract year, input opt_nextra): one candidate per winter "
                   "month, a copy of that month's last cargo; value from the scenario grid (M$)", "L")
        colheads(R_EX + 1, "B", ["#", "Contract year", "Month", "Copy of cargo", "E[max(value,0)] M$ (option)",
                                 "Value today M$" + ("" if lt else " (better month)"), "Intrinsic = MAX(today,0)",
                                 "Rank in its year", "Counted (1/0)", "Value counted M$", "Intrinsic counted M$"])
        xr = lambda c_: f"${c_}${X0}:${c_}${XE}"  # noqa: E731
        xrows = []
        for j, (_, _, i) in enumerate(cand):
            r, c = X0 + j, {k: f"${CL[k]}${CG0 + i}" for k in CL}
            gv = f"${xV(j)}${G0}:${xV(j)}${GE}"
            if lt:
                v0 = f"={c['M0']}+{c['vintr']}"
            else:
                sale = f"({c['a']}*MAX({c['h']},{c['hN']})+{c['c0']})"
                mm = f"({sale}-{c['ttf']}-{c['disc']})"
                v0 = (f"={c['trun']}*{sale}-{c['trvoy']}-{c['nweun']}*({c['ttf']}+{c['disc']})+{c['nwevoy']}"
                      f"+{c['qup']}*MAX({mm},0)+{c['qdn']}*MAX(-{mm},0)")
            xrows.append([j + 1, f"={c['cy']}", f"=DATE(YEAR({c['arr']}),MONTH({c['arr']}),1)", f"={c['label']}",
                          f"=SUMPRODUCT({PR},({gv}>0)*{gv})", v0, f"=MAX(G{r},0)",
                          f'=COUNTIFS({xr("C")},C{r},{xr("F")},">"&F{r})+COUNTIFS({xr("C")},C{r},{xr("F")},F{r},'
                          f'{xr("B")},"<"&B{r})+1',
                          f"=IF(I{r}<=opt_nextra,1,0)", f"=J{r}*F{r}", f"=J{r}*H{r}"])
        fset(f"B{X0}", xrows)
        ws.range(f"D{X0}:D{XE}").number_format = "mmm-yy"
        ws.range(f"F{X0}:H{XE}").number_format = "0.000"
        ws.range(f"I{X0}:J{XE}").number_format = "0"
        ws.range(f"K{X0}:L{XE}").number_format = "0.000"
        box(f"B{X0}:L{XE}")
        # ---- by year
        head(R_YR, "BY CONTRACT YEAR (M$)", "Q")
        if lt:
            yk = [("cy", "Contract year", "0"), ("n", "Cargoes", "0"), ("un", "TR unload TBtu", "0.00"),
                  ("cgI", "Cancel gain intrinsic", "0.000"), ("cgT", "Cancel gain total", "0.000"),
                  ("ncan", "Cargoes cancelled (expected)", "0.00"), ("vI", "Volume intrinsic", "0.000"),
                  ("vE", "Volume extrinsic", "0.000"), ("vT", "Volume total", "0.000"),
                  ("lI", "Volume given up, intrinsic", "0.000"), ("lT", "Volume given up, total", "0.000"),
                  ("xI", "Extra cargoes intrinsic", "0.000"), ("xT", "Extra cargoes total", "0.000"),
                  ("xN", "Extra cargoes, no cap (upper bound)", "0.000"),
                  ("cI", "Combined intrinsic", "0.000"), ("cT", "Combined total", "0.000"),
                  ("pm", "Combined $/MMBtu", "0.0000")]
        else:
            yk = [("cy", "Contract year", None), ("n", "Cargoes", "0"), ("un", "TR unload TBtu", "0.00"),
                  ("vI", "Volume intrinsic", "0.000"), ("vT", "Volume total", "0.000"),
                  ("iI", "Intramonth intrinsic", "0.000"), ("iT", "Intramonth total", "0.000"),
                  ("oI", "Overlap volume x intramonth, intrinsic", "0.000"), ("oT", "Overlap, total", "0.000"),
                  ("kI", "Cancellation intrinsic", "0.000"), ("kT", "Cancellation total", "0.000"),
                  ("kN", "Cancellation if every cargo were cancellable (upper bound)", "0.000"),
                  ("xI", "Extra cargoes intrinsic", "0.000"), ("xT", "Extra cargoes total", "0.000"),
                  ("xN", "Extra cargoes, no cap (upper bound)", "0.000"),
                  ("cI", "Combined intrinsic", "0.000"), ("cT", "Combined total", "0.000"),
                  ("pm", "Combined $/MMBtu", "0.0000")]
        Y = {k: L(2 + j) for j, (k, _, _) in enumerate(yk)}
        colheads(R_YR + 1, "B", [h for _, h, _ in yk])
        Y0 = R_YR + 2
        YT = Y0 + len(years)
        yrows = []
        for i, cy in enumerate(years):
            r = Y0 + i
            cyc = f"$B{r}"
            sm = lambda k: f"SUMIFS({rng(k)},{rng('cy')},{cyc})"  # noqa: E731
            f_ = {"cy": cy, "n": f"=COUNTIF({rng('cy')},{cyc})", "un": f"={sm('trun')}",
                  "vI": f"={sm('vintr')}", "vT": f"={sm('vtot')}", "pm": f"={Y['cT']}{r}/{Y['un']}{r}",
                  "xI": f"=SUMIFS({xr('L')},{xr('C')},{cyc})", "xT": f"=SUMIFS({xr('K')},{xr('C')},{cyc})",
                  "xN": f"=SUMIFS({xr('F')},{xr('C')},{cyc})"}
            if lt:
                ac = yagg[cy]
                p = lambda a: f"SUMPRODUCT({PR},${a}${G0}:${a}${GE})"  # noqa: E731
                f_ |= {"cgI": f"={sm('cgI')}", "cgT": f"={p(ac['gross'])}", "ncan": f"={p(ac['ncan'])}",
                       "vE": f"={Y['vT']}{r}-{Y['vI']}{r}", "lI": f"=-{sm('lI')}", "lT": f"=-{p(ac['lost'])}",
                       "cI": f"={Y['cgI']}{r}+{Y['vI']}{r}+{Y['lI']}{r}+{Y['xI']}{r}",
                       "cT": f"={Y['cgT']}{r}+{Y['vT']}{r}+{Y['lT']}{r}+{Y['xT']}{r}"}
            else:
                f_ |= {"iI": f"={sm('iintr')}", "iT": f"={sm('itot')}", "oI": f"={sm('ovI')}", "oT": f"={sm('ovT')}",
                       "kI": f"={sm('cintr')}", "kT": f"={sm('ctot')}", "kN": f"={sm('canc')}",
                       "cI": f"={Y['vI']}{r}+{Y['iI']}{r}+{Y['oI']}{r}+{Y['kI']}{r}+{Y['xI']}{r}",
                       "cT": f"={Y['vT']}{r}+{Y['iT']}{r}+{Y['oT']}{r}+{Y['kT']}{r}+{Y['xT']}{r}"}
            yrows.append([f_[k] for k, _, _ in yk])
        fset(f"B{Y0}", yrows)
        tot_row = ["Total"] + [f"=SUM({Y[k]}{Y0}:{Y[k]}{YT - 1})" for k, _, _ in yk[1:-1]] + [
            f"={Y['cT']}{YT}/{Y['un']}{YT}"]
        fset(f"B{YT}", [tot_row])
        for k, _, fm in yk:
            if fm:
                ws.range(f"{Y[k]}{Y0}:{Y[k]}{YT}").number_format = fm
        box(f"B{Y0}:{Y['pm']}{YT}")
        rg = ws.range(f"B{YT}:{Y['pm']}{YT}")
        rg.api.Font.Bold, rg.api.Interior.Color = True, ORANGE
        # ---- final value
        head(R_FIN, "FINAL VALUE ($/MMBtu = M$ / total TR unload; positive = value to BGN as Seller; undiscounted)", "F")
        put(f"G{R_FIN}", '="CP = "&TEXT(opt_slope,"0%")&" HH(M-1) + "&TEXT(opt_const,"0.000")&" x escalation"' if lt
            else '="CP = TTF(M) - "&TEXT(opt_const,"0.000")', bold=True)
        colheads(R_FIN + 1, "B", ["$/MMBtu delivered", "Intrinsic", "Extrinsic", "Total", "M$ total"])
        D = f"${Y['un']}${YT}"
        yt = lambda k: f"{Y[k]}{YT}"  # noqa: E731

        def line(lab, kI, kT):
            return (lab, f"={yt(kI)}/{D}", f"=({yt(kT)}-{yt(kI)})/{D}", f"={yt(kT)}/{D}", f"={yt(kT)}")

        if lt:
            fin = [line("Cancellation: NWE gain on the cancelled cargoes (up to 1 winter + 3 summer / year)", "cgI",
                        "cgT"),
                   line("Volume (3.5-3.8 TBtu +/-5%, ship-capped), every cargo", "vI", "vT"),
                   line("Volume option given up on the cancelled cargoes", "lI", "lT"),
                   line("Extra winter cargoes: up to 2 / year (Nov-Mar), 30 days' notice", "xI", "xT"),
                   line("TOTAL OPTION VALUE", "cI", "cT")]
            eq = f"={yt('cT')}/(SUMPRODUCT({rng('cpi')},{rng('trun')})*(1-opt_f))"
            eq_lab = "Same value as a cut in the HH constant (2026 $) of"
            memos = [("Cargoes cancelled over the term, expected (of 40 allowed)", f"={yt('ncan')}", "0.0"),
                     ("Extra cargoes if all 5 winter months were allowed (upper bound), $/MMBtu", f"={yt('xN')}/{D}", "0.0000")]
        else:
            fin = [line("Volume (3.5-3.8 TBtu +/-5%, ship-capped)", "vI", "vT"),
                   line("Intramonth pricing, H2 windows: sale at TTF(M) or TTF(M+1)", "iI", "iT"),
                   line("Overlap: the volume decision uses the better month", "oI", "oT"),
                   line("Cancellation: 4 cargoes / contract year, 30 days' notice", "kI", "kT"),
                   line("Extra winter cargoes: up to 2 / year (Nov-Mar), 30 days' notice", "xI", "xT"),
                   line("TOTAL OPTION VALUE", "cI", "cT")]
            eq = f"={yt('cT')}/(SUM({rng('trun')})*(1-opt_f))"
            eq_lab = "Same value as a rise in x of"
            memos = [("Cancellation if every cargo were cancellable (upper bound), $/MMBtu", f"={yt('kN')}/{D}",
                      "0.0000"), ("Extra cargoes if all 5 winter months were allowed (upper bound), $/MMBtu", f"={yt('xN')}/{D}", "0.0000")]
        assert len(fin) == n_fin and len(memos) == n_memo
        for i, row in enumerate(fin):
            r = R_FIN + 2 + i
            hot = i == len(fin) - 1
            for j, v in enumerate(row):
                put(f"{'BCDEF'[j]}{r}", v, bold=hot, fill=ORANGE if hot else None, border=True,
                    fmt=("#,##0.00" if j == 4 else "0.0000") if j else None)
        put(f"B{R_TOT + 1}", eq_lab, border=True)
        put(f"E{R_TOT + 1}", eq, bold=True, fill=ORANGE, fmt="0.0000", border=True)
        for k_, (lab, fx, fm) in enumerate(memos):
            put(f"B{R_TOT + 2 + k_}", lab, border=True, italic=True)
            if fx:
                put(f"E{R_TOT + 2 + k_}", fx, fmt=fm, border=True, italic=True)
        name("opt_total", f"$E${R_TOT}")
        # ---- sensitivities: Excel data tables
        head(R_SENS, "SENSITIVITY TO THE BOTAS PRICE (Excel data table: puts each value of column B into the "
                     + ("CP constant" if lt else "x") + " input and recalculates the tab)", "F")
        colheads(R_SENS + 1, "B", ["HH constant (2026 $)" if lt else "Offer x", "Intrinsic $/MMBtu",
                                   "Extrinsic $/MMBtu", "Total $/MMBtu", "M$ total"])
        r0 = R_SENS + 2
        put(f"B{r0}", "at the inputs below ->", italic=True)
        for c in "CDEF":
            put(f"{c}{r0}", f"={c}{R_TOT}", italic=True, fmt="#,##0.00" if c == "F" else "0.0000")
        ws.range(f"B{r0 + 1}").options(transpose=True).value = [float(x) for x in levels]
        ws.range(f"B{r0}:F{r0 + len(levels)}").api.Table(None, ws.range(f"C{inp_row['opt_const']}").api)
        ws.range(f"B{r0 + 1}:B{r0 + len(levels)}").number_format = "0.000"
        ws.range(f"B{r0 + 1}:B{r0 + len(levels)}").api.Interior.Color = YELLOW
        ws.range(f"C{r0 + 1}:E{r0 + len(levels)}").number_format = "0.0000"
        ws.range(f"F{r0 + 1}:F{r0 + len(levels)}").number_format = "#,##0.00"
        box(f"B{r0}:F{r0 + len(levels)}")
        r2 = None
        if levels2:
            head(R_SENS2, "SENSITIVITY TO THE TTF M/M+1 CORRELATION (Excel data table on the correlation input)", "F")
            colheads(R_SENS2 + 1, "B", ["Corr TTF(M) - TTF(M+1)", "Intramonth $/MMBtu", "Total $/MMBtu",
                                        "M$ total"])
            r2 = R_SENS2 + 2
            put(f"B{r2}", "at the inputs below ->", italic=True)
            for c, src_ in zip("CDE", (f"E{R_FIN + 3}", f"E{R_TOT}", f"F{R_TOT}")):
                put(f"{c}{r2}", f"={src_}", italic=True, fmt="#,##0.00" if c == "E" else "0.0000")
            ws.range(f"B{r2 + 1}").options(transpose=True).value = [float(x) for x in levels2]
            ws.range(f"B{r2}:E{r2 + len(levels2)}").api.Table(None, ws.range(f"C{inp_row['opt_rho_mm1']}").api)
            ws.range(f"B{r2 + 1}:B{r2 + len(levels2)}").number_format = "0.000"
            ws.range(f"B{r2 + 1}:B{r2 + len(levels2)}").api.Interior.Color = YELLOW
            ws.range(f"C{r2 + 1}:D{r2 + len(levels2)}").number_format = "0.0000"
            ws.range(f"E{r2 + 1}:E{r2 + len(levels2)}").number_format = "#,##0.00"
            box(f"B{r2}:E{r2 + len(levels2)}")
        # ---- widths, view
        ws.range("A:A").column_width = 2
        ws.range("B:B").column_width = 40
        last_col = ws.used_range.last_cell.column
        ws.range(f"C1:{L(max(last_col, 20))}1").column_width = 11
        ws.activate()
        ws.range("A1").select()
        app.api.ActiveWindow.DisplayGridlines = False
        app.api.Calculation = -4105                                # automatic
        app.api.CalculateFull()
        res = {"final": ws.range(f"B{R_FIN + 2}:F{R_TOT + 1 + n_memo}").value,
               "sens": ws.range(f"B{r0}:F{r0 + len(levels)}").value,
               "sens2": ws.range(f"B{r2}:E{r2 + len(levels2)}").value if r2 else None,
               "years": ws.range(f"B{Y0}:{Y['pm']}{YT}").value,
               "year_heads": [h for _, h, _ in yk]}
        errs = ws.used_range.api.SpecialCells(-4123, 16) if _has_errors(ws) else None   # formulas giving errors
        res["errors"] = errs.Address if errs is not None else "none"
        book.save()
        book.close()
    finally:
        app.quit()
    return res


def main(argv=None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("workbook", type=Path)
    ap.add_argument("--deal", choices=["lt", "mt"], required=True)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    o = yaml.safe_load(INPUTS[a.deal].read_text(encoding="utf-8"))["options"]
    df, meta = load_workbook_data(a.workbook, a.deal)
    d = prepare(df, meta, o)
    print(f"{a.deal.upper()}: {len(d)} cargoes, {d.tr_un.sum():.2f} TBtu, CP level {meta['cp_level']:.4f}, "
          f"base {meta['base_port']}")
    keys = (["cancel_intr", "cancel", "vol_intr", "vol", "lost_intr", "lost_vol", "intr", "combined", "n_cancel"]
            + ["extra_intr", "extra", "extra_nocap"] if a.deal == "lt" else
            ["extra_intr", "extra", "extra_nocap", "vol_intr", "vol", "intra_intr", "intra", "ovl_intr", "ovl", "cancel_intr", "cancel", "cancel_nocap",
             "intr", "combined"])
    for lab, live in (("Monte Carlo + exact volume", False), ("Live-tab method in Python", True)):
        t = price(d, meta, o, live)
        print(f"{lab}:  " + "  ".join(f"{k} {t[k]:.3f}" for k in keys)
              + f"  -> {t['per_mmbtu']['combined']:.4f} $/MMBtu")
    if a.out:
        res = write_live_tab(a.workbook, a.out, a.deal, o)
        print("Excel tab, final value:")
        for row in res["final"]:
            print("   ", row)
        print("By year:", res["year_heads"])
        for row in res["years"]:
            print("   ", [round(x, 3) if isinstance(x, float) else x for x in row])
        print("Sensitivity (data table):")
        for row in res["sens"]:
            print("   ", row)
        if res["sens2"]:
            print("Correlation sensitivity:")
            for row in res["sens2"]:
                print("   ", row)
        print("Error cells:", res["errors"])
        print(f"Workbook: {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
