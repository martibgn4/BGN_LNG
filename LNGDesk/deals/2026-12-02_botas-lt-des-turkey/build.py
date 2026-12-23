"""BOTAS long-term DES Turkey (2032-41), HH- or Brent-indexed: pricing workbook (trader, 02-Dec-26).

Same economics as the MT deal (../2026-12-02_botas-mt-des-turkey/build.py): the cargo is bought at the
fair FOB Sabine (its DES NWE netback at Gate), so the breakeven DES Turkey price is the equivalent
DES NWE plus the extra shipping. On top, both legs are hedged 24 months ahead (trader, 02-Dec-26): we buy DES at TTF, so we BUY TTF
futures; we sell at HH or Brent, so we SELL HH or Brent futures:

    net per MMBtu sold = P x (1 - f - g) - h - TTF x g
        f = payment days / 365 x finance rate             (finance on the sale price)
        g = IM % x funding rate x hedge years             (IM on both legs' notional)
        h = fee per leg x legs                            (hedging bid-offer / fees)
    breakeven P = (TR costs + fair FOB x Q_load) / Q_unload_TR + h + TTF x g) / (1 - f - g)

    HH:    constant (2026 $) = (P - slope x HH(month prior)) / CPI adj; flat over the term weighted by qty
    Brent: slope = P / Brent(3,0,1);                                   flat = sum(Q P) / sum(Q Brent)

    python LNGDesk/deals/2026-12-02_botas-lt-des-turkey/build.py [--no-excel] [--market-csv PATH]
"""
from __future__ import annotations

import argparse
import importlib.util
import math
import sys
from datetime import date
from pathlib import Path

import pandas as pd
import yaml
from openpyxl import Workbook
from openpyxl.formatting.rule import CellIsRule
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter as gl
from openpyxl.worksheet.datavalidation import DataValidation

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))

from LNGDesk import market_data as md  # noqa: E402

_spec = importlib.util.spec_from_file_location("mt_build", HERE.parent / "2026-12-02_botas-mt-des-turkey" / "build.py")
mt = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mt)
from_mt = ("F_BASE", "F_BOLD", "F_HEAD", "F_TITLE", "F_WHITE", "F_NOTE", "NAVY", "GREEN", "YELLOW", "ORANGE", "BOX",
           "N2", "N3", "MUSD", "PX", "DATE", "MONTH", "_cell", "_name")
globals().update({k: getattr(mt, k) for k in from_mt})

FOB_CFG = ROOT / "LNGDesk" / "config" / "fob_us.yaml"
OUT_DIR = ROOT / "LNGDesk" / "output" / "deals"
PCT = "0.00%"


# ---- market data -----------------------------------------------------------------------------
def sp_annual(path: str, sheet: str, rows: dict) -> dict[str, pd.Series]:
    """S&P Global annual nominal outlook: {key: Series(year -> value)}."""
    import openpyxl
    ws = openpyxl.load_workbook(path, read_only=True, data_only=True)[sheet]
    data = list(ws.iter_rows(values_only=True))
    head = next(r for r in data if r and r[1] == "Importer")
    years = {i: int(v) for i, v in enumerate(head) if isinstance(v, (int, float))}
    out = {}
    for key, (a, b) in rows.items():
        row = next(r for r in data if r and r[1] == a and r[2] == b)
        out[key] = pd.Series({y: float(row[i]) for i, y in years.items() if row[i] is not None})
    return out


def forward_then_sp(fwd: pd.Series, sp: pd.Series, months: list[pd.Timestamp]) -> tuple[pd.Series, pd.Series]:
    """Forwards where quoted (gaps inside the strip interpolated), then S&P annual x the monthly shape
    of the last full calendar year of forwards."""
    fwd = fwd.sort_index()
    last = fwd.index.max()
    full_years = [y for y in sorted(set(fwd.index.year)) if fwd[fwd.index.year == y].size == 12]
    shape_year = full_years[-1]
    yr = fwd[fwd.index.year == shape_year]
    shape = (yr / yr.mean()).set_axis(yr.index.month)
    vals, src = {}, {}
    inside = fwd.reindex(pd.DatetimeIndex([m for m in months if m <= last])).interpolate()
    for m in months:
        if m <= last:
            vals[m] = float(inside[m])
            src[m] = "Bloomberg fwd" if m in fwd.index else "Bloomberg fwd (interpolated)"
        else:
            vals[m] = float(sp[m.year] * shape[m.month])
            src[m] = f"S&P Global Nov-26 x {shape_year} shape"
    return pd.Series(vals), pd.Series(src)


def shaped_freight(mk: dict, months) -> list[float]:
    """Charter $/d = yearly average x monthly shape (trader, 07-Dec-26)."""
    shp = [v / (sum(mk["freight_shape_usd_day"]) / 12) for v in mk["freight_shape_usd_day"]]
    return [mk["freight_yearly_avg_usd_day"][m.year] * shp[m.month - 1] for m in months]


def pull_market(inp: dict) -> tuple[pd.DataFrame, dict]:
    cfg = yaml.safe_load(FOB_CFG.read_text(encoding="utf-8"))
    mk = inp["market"]
    months = md.month_range(mk["months"]["first"], mk["months"]["last"])
    sp = sp_annual(mk["sp_global_file"], mk["sp_sheet"], mk["sp_rows"])
    cols, meta = {}, {}
    for key, root, label in (("ttf", cfg["sources"]["ttf"]["root"], "ICE Endex TTF USD/MMBtu (TMR) settle"),
                             ("hh", "NG", "NYMEX Henry Hub (NG) settle"), ("brent", "CO", "ICE Brent (CO) settle")):
        print(f"Pulling {label} ...")
        s = md.bbg_monthly_curve(root, months, "px_settle", "px_settle_last_dt", label, require_all=False)
        cols[key], cols[f"{key}_source"] = forward_then_sp(s.values, sp[key], months)
        meta[key] = f"{label}, as of {s.as_of:%d-%b-%y}, quoted to {s.values.index.max():%b-%y}; then S&P Global " \
                    f"Nov-26 annual nominal x last full forward year's monthly shape"
    print("Pulling fuel oil ...")
    fuel = md.fuel_oil_price(cfg["sources"]["fuel_oil"])
    market = pd.DataFrame(cols, index=pd.DatetimeIndex(months, name="month"))
    market["nwe"] = mk["nwe_discount"]
    market["freight"] = shaped_freight(mk, market.index)
    meta |= {"fuel": float(fuel.values), "fuel_label": fuel.label(),
             "nwe": f"{mk['nwe_discount']:.2f} flat (desk beyond the Platts curve, which ends 2029)",
             "freight": "Main FREIGHT yearly average (default 84,000 $/d owned vessel) x Spark30FFA Cal-28 monthly shape "
                        "(formula)"}
    return market, meta


# ---- schedule and Python model ---------------------------------------------------------------
def schedule(ts: dict) -> list[dict]:
    rows = []
    for y in range(ts["first_year"], ts["last_year"] + 1):
        seen = {}
        for month, day in ts["slots"]:
            seen[month] = seen.get(month, 0) + 1
            rows.append({"cy": y, "label": f"{pd.Timestamp(y, month, 1):%b-%y} #{seen[month]}",
                         "arrival": pd.Timestamp(y, month, day)})
    return rows


def _ms(ts):
    return pd.Timestamp(ts.year, ts.month, 1)


def _add_m(ts, n):
    return _ms(ts) + pd.DateOffset(months=n)


def model(inp, mt_inp, market, fuel, offers, base_port, worst_port) -> pd.DataFrame:
    c, k, ports = mt_inp["cargo"], mt_inp["costs"], mt_inp["ports"]
    ts, pr, hg, fs = inp["termsheet"], inp["pricing"], inp["hedging"], inp["fob_supply"]
    q = c["load_qty_tbtu"]
    m3 = c["vessel_capacity_m3"] * c["fill_ratio"]
    bo = c["laden_boiloff_per_day"] + c["ballast_boiloff_per_day"]
    spd, pdays, cap = c["speed_knots"], c["port_days"], ts["port_charge_cap_musd"]
    f = k["payment_days"] / 365 * k["finance_rate"]
    g = hg["im_pct_of_notional"] * hg["funding_rate"] * hg["hedge_months_before_delivery"] / 12
    h = hg["fee_per_leg_usd_mmbtu"] * hg["legs"]

    def sea(p):
        return ports[p]["distance_nm"] / spd / 24

    def leg(p, charter, esc, capped):
        rt = 2 * sea(p) + pdays
        un = q - bo * m3 * rt / 2 * c["conversion_mmbtu_per_m3"] / 1e6
        chg = ports[p]["port_charges_musd"] * esc
        if capped:
            chg = min(chg, cap)              # flat cap, not escalated (trader, 07-Dec-26)
        return rt, un, charter * rt / 1e6, fuel * c["fo_consumption_t_per_day"] * rt / 1e6, chg

    out = []
    sched = schedule(ts)
    n_cy = pd.Series([w["cy"] for w in sched]).value_counts()
    ins_c = inp["insurance"]                    # insurance to BOTAS (trader, 09-Dec-26), M$ per cargo
    ins = (ins_c["amount_musd"] * ins_c["rate_pa"] * (sched[-1]["arrival"] - pd.Timestamp(ins_c["signing_date"])).days
           / 365 / len(sched))
    for i, w in enumerate(sched, 1):
        mm = _ms(w["arrival"])
        load = w["arrival"] - pd.Timedelta(days=sea(base_port))
        lm = _ms(load)
        nm = _ms(load + pd.Timedelta(days=sea(mt_inp["nwe_port"])))
        ttf = market.at[nm, "ttf"]
        des_nwe = ttf + market.at[nm, "nwe"]
        charter = market.at[lm, "freight"]
        esc = (1 + k["inflation_pa"]) ** (mm.year - k["inflation_base_year"])
        cpi = (1 + pr["us_cpi_pa"]) ** (w["cy"] - 1 - ts["cpi0_year"])
        _, un, ch, fu, chg = leg(mt_inp["nwe_port"], charter, esc, False)
        fob = (des_nwe * un - ch - fu - (k["sabine_port_charges_musd"] * esc + chg + k["gate_eua_musd"] * esc
                                          + ports[mt_inp["nwe_port"]]["straits_musd"])) / q
        hh = market.at[_add_m(mm, -1), "hh"]
        brent = round(sum(market.at[_add_m(mm, -j), "brent"] for j in (1, 2, 3)) / 3, 2)
        hh_load = market.at[lm, "hh"]
        fesc = (1 + fs["fee_inflation_pa"]) ** (load.year - fs["fee_base_year"])
        fob_px = fs["hh_slope"] * hh_load + fs["constant"] + fs["escalated_fee"] * fesc
        guar = fs["guarantee_musd"] * fs["guarantee_fee_pa"] / n_cy[w["cy"]]   # M$ per cargo (trader, 08-Dec-26)
        nwe_un = leg(mt_inp["nwe_port"], charter, esc, False)[1]
        row = {"n": i, "cy": w["cy"], "label": w["label"], "month_m": mm, "ttf_nwe": ttf, "fair_fob": fob,
               "hh": hh, "brent301": brent, "cpi": cpi, "fob_hh": hh_load, "fob_esc": fesc, "fob_px": fob_px,
               "fob_guar_cost": guar, "ins": ins, "nwe_ship": (des_nwe * nwe_un - fob * q) / nwe_un}
        for tag, p in (("base", base_port), ("worst", worst_port)):
            _, un, ch, fu, chg = leg(p, charter, esc, True)
            cost = ins + fob * q + ch + fu + k["sabine_port_charges_musd"] * esc + chg + k["turkey_eua_musd"] * esc \
                + ports[p]["straits_musd"]
            be = ((cost + k["target_margin_musd"]) / un + h + ttf * g) / (1 - f - g)
            cp_hh = pr["hh_slope"] * hh + offers["hh_const"] * cpi
            cp_br = offers["brent_slope"] * brent
            row |= {f"{tag}_unload": un, f"{tag}_be_price": be,
                    f"{tag}_be_hh_const": (be - pr["hh_slope"] * hh) / cpi, f"{tag}_be_brent_slope": be / brent,
                    f"{tag}_fin_hh": cp_hh * f, f"{tag}_fin_brent": cp_br * f,
                    f"{tag}_im_hh": (cp_hh + ttf) * g, f"{tag}_im_brent": (cp_br + ttf) * g,
                    f"{tag}_pnl_hh": (cp_hh * (1 - f - g) - h - ttf * g) * un - cost,
                    f"{tag}_pnl_brent": (cp_br * (1 - f - g) - h - ttf * g) * un - cost}
            # FOB Sabine supply (HH-linked): same voyage, purchase at fob_px; solve for the target margin
            sw = fs["hedge_hh_offer"]
            buy_fin = fob_px * q * fs["buy_finance_days"] / 365 * k["finance_rate"]     # buy-side finance M$
            cf = cost - fob * q + fob_px * q + buy_fin + guar
            p_hh = ((cf + fs["target_margin_musd"]) / un + sw * (h + fob_px * g)) / (1 - f - sw * g)
            p_br = ((cf + fs["target_margin_musd"]) / un + h + fob_px * g) / (1 - f - g)
            ship = (cost - fob * q - ins) / un      # charter + fuel + ports + EUA + straits, $/MMBtu delivered
            row |= {f"{tag}_fin_be": be * f, f"{tag}_ship": ship, f"{tag}_ins_px": ins / un,
                    f"{tag}_fob_fin": p_hh * f + (buy_fin + guar) / un, f"{tag}_fob_ship": ship}
            row |= {f"{tag}_fob_cost": cf, f"{tag}_fob_p_hh": p_hh, f"{tag}_fob_hh_const": (p_hh - pr["hh_slope"] * hh) / cpi,
                    f"{tag}_fob_p_br": p_br, f"{tag}_fob_br_slope": p_br / brent,
                    f"{tag}_fob_pnl_hh": (cp_hh * (1 - f - sw * g) - sw * (h + fob_px * g)) * un - cf,
                    f"{tag}_fob_pnl_br": (cp_br * (1 - f - g) - h - fob_px * g) * un - cf}
        out.append(row)
    return pd.DataFrame(out).set_index("n")


def flat(py, tag):
    w = py[f"{tag}_unload"]
    return {"hh": ((py[f"{tag}_be_price"] - py.attrs["hh_slope"] * py["hh"]) * w).sum() / (py["cpi"] * w).sum(),
            "brent": (py[f"{tag}_be_price"] * w).sum() / (py["brent301"] * w).sum()}


# ---- workbook --------------------------------------------------------------------------------
FG = "(pay_days/365*fin_rate+im_pct*fund_rate*hedge_m/12)"   # price-scaled cost share f + g
G = "(im_pct*fund_rate*hedge_m/12)"
H = "(hedge_fee*hedge_legs)"

COLS = [
    ("n", "A", "#", "0", None),
    ("cy", "B", "Contract year", "0", None),
    ("label", "C", "Cargo", None, None),
    ("arrival", "D", "Arrival TR (assumed)", DATE, None),
    ("month_m", "E", "Unloading month", MONTH, "=DATE(YEAR(D{r}),MONTH(D{r}),1)"),
    ("tr_sea", "F", "Sea days TR base", N2, "=INDEX(port_dist,MATCH(base_port,port_names,0))/speed/24"),
    ("load", "G", "Load date Sabine", DATE, "=D{r}-F{r}"),
    ("load_month", "H", "Load month (charter)", MONTH, "=DATE(YEAR(G{r}),MONTH(G{r}),1)"),
    ("nwe_sea", "I", "Sea days NWE", N2, "=INDEX(port_dist,MATCH(nwe_port,port_names,0))/speed/24"),
    ("nwe_month", "J", "NWE price month", MONTH, "=DATE(YEAR(G{r}+I{r}),MONTH(G{r}+I{r}),1)"),
    ("ttf_nwe", "K", "TTF NWE month", N3, "=INDEX(mkt_ttf,MATCH(J{r},mkt_month,0))"),
    ("nwe_disc", "L", "NWE disc", N3, "=INDEX(mkt_nwe,MATCH(J{r},mkt_month,0))"),
    ("des_nwe", "M", "DES NWE $/MMBtu", N3, "=K{r}+L{r}"),
    ("charter", "N", "Charter $/d (load month)", "#,##0", "=INDEX(mkt_charter,MATCH(H{r},mkt_month,0))"),
    ("esc", "O", "Port/EUA escalation", "0.0000", "=(1+infl)^(YEAR(E{r})-infl_base)"),
    ("cpi", "P", "US CPI adj (CPIy/CPI0)", "0.0000", "=(1+us_cpi)^(B{r}-1-cpi0_year)"),
    ("hh", "Q", "HH month prior", N3, "=INDEX(mkt_hh,MATCH(EDATE(E{r},-1),mkt_month,0))"),
    ("brent301", "R", "Brent (3,0,1) $/bbl", N2,
     "=ROUND(AVERAGE(INDEX(mkt_brent,MATCH(EDATE(E{r},-1),mkt_month,0)),INDEX(mkt_brent,MATCH(EDATE(E{r},-2),mkt_month,0)),"
     "INDEX(mkt_brent,MATCH(EDATE(E{r},-3),mkt_month,0))),2)"),
    ("fix_cost", "S", "Hedge fee + IM on TTF leg $/MMBtu", PX, f"={H}+K{{r}}*{G}"),
    # NWE leg
    ("nwe_rt", "T", "NWE round trip days", N2, "=2*I{r}+port_days"),
    ("nwe_unload", "U", "NWE unload TBtu", N3, "=qty-(bo_laden+bo_ballast)*vessel_m3*fill_ratio*T{r}/2*conv/1000000"),
    ("nwe_costs", "V", "NWE charter+fuel+ports+EUA M$", MUSD,
     "=N{r}*T{r}/1000000+fo_price*fo_cons*T{r}/1000000+(sabine_chg+INDEX(port_chg,MATCH(nwe_port,port_names,0)))*O{r}"
     "+gate_eua*O{r}+INDEX(port_straits,MATCH(nwe_port,port_names,0))"),
    ("fair_fob", "W", "FAIR FOB $/MMBtu", PX, "=(M{r}*U{r}-V{r})/qty"),
]


def _tr_cols(tag, c0, port_name):
    """Columns of one Türkiye leg, starting at column index c0."""
    L = [gl(c0 + i) for i in range(15)]
    sea, rt, un, cost, be, hhc, brs, cphh, cpbr, finhh, finbr, imhh, imbr, pnlhh, pnlbr = L
    return [
        (f"{tag}_sea", sea, f"Sea days TR {tag}", N2, f"=INDEX(port_dist,MATCH({port_name},port_names,0))/speed/24"),
        (f"{tag}_rt", rt, f"TR {tag} round trip days", N2, f"=2*{sea}{{r}}+port_days"),
        (f"{tag}_unload", un, f"TR {tag} unload TBtu", N3,
         f"=qty-(bo_laden+bo_ballast)*vessel_m3*fill_ratio*{rt}{{r}}/2*conv/1000000"),
        (f"{tag}_cost", cost, f"TR {tag} FOB + voyage + ports + insurance M$", MUSD,
         f"=CC{{r}}+W{{r}}*qty+N{{r}}*{rt}{{r}}/1000000+fo_price*fo_cons*{rt}{{r}}/1000000+sabine_chg*O{{r}}"
         f"+MIN(INDEX(port_chg,MATCH({port_name},port_names,0))*O{{r}},cap)+tr_eua*O{{r}}"
         f"+INDEX(port_straits,MATCH({port_name},port_names,0))"),
        (f"{tag}_be_price", be, f"TR {tag} BREAKEVEN DES $/MMBtu", PX, f"=(({cost}{{r}}+margin)/{un}{{r}}+S{{r}})/(1-{FG})"),
        (f"{tag}_be_hh_const", hhc, f"TR {tag} BE HH constant (2026 $)", PX, f"=({be}{{r}}-hh_slope*Q{{r}})/P{{r}}"),
        (f"{tag}_be_brent_slope", brs, f"TR {tag} BE Brent slope", PCT, f"={be}{{r}}/R{{r}}"),
        (f"{tag}_cp_hh", cphh, f"CP HH at offer", PX, "=hh_slope*Q{r}+hh_const*P{r}"),
        (f"{tag}_cp_brent", cpbr, f"CP Brent at offer", PX, "=brent_slope*R{r}"),
        (f"{tag}_fin_hh", finhh, f"TR {tag} finance cost, HH offer", PX, f"={cphh}{{r}}*pay_days/365*fin_rate"),
        (f"{tag}_fin_brent", finbr, f"TR {tag} finance cost, Brent offer", PX, f"={cpbr}{{r}}*pay_days/365*fin_rate"),
        (f"{tag}_im_hh", imhh, f"TR {tag} IM cost (TTF + HH legs), HH offer", PX, f"=({cphh}{{r}}+K{{r}})*{G}"),
        (f"{tag}_im_brent", imbr, f"TR {tag} IM cost (TTF + Brent legs), Brent offer", PX, f"=({cpbr}{{r}}+K{{r}})*{G}"),
        (f"{tag}_pnl_hh", pnlhh, f"TR {tag} P&L HH offer M$", MUSD, f"=({cphh}{{r}}*(1-{FG})-S{{r}})*{un}{{r}}-{cost}{{r}}"),
        (f"{tag}_pnl_brent", pnlbr, f"TR {tag} P&L Brent offer M$", MUSD, f"=({cpbr}{{r}}*(1-{FG})-S{{r}})*{un}{{r}}-{cost}{{r}}"),
    ]


COLS += _tr_cols("base", 24, "base_port") + _tr_cols("worst", 39, "worst_port")

# ---- alternative supply: FOB Sabine HH-linked (trader, 07-Dec-26) -----------------------------
FOB_SHARED = [
    ("fob_hh", "BB", "HH load month (FOB index)", N3, "=INDEX(mkt_hh,MATCH(H{r},mkt_month,0))"),
    ("fob_esc", "BC", "FOB fee escalation", "0.0000", "=(1+fob_infl)^(YEAR(G{r})-fob_base)"),
    ("fob_px", "BD", "FOB SABINE $/MMBtu", PX, "=fob_slope*BB{r}+fob_const+fob_fee*BC{r}"),
]
FOB_F = "(pay_days/365*fin_rate)"


def _fob_cols(tag, c0, cost, un):
    L = [gl(c0 + i) for i in range(7)]
    cf, phh, hhc, pbr, brs, pnh, pnb = L
    return [
        (f"{tag}_fob_cost", cf, f"TR {tag} FOB Sabine incl. buy finance + guarantee + voyage + ports M$", MUSD,
         f"={cost}{{r}}-W{{r}}*qty+BD{{r}}*qty*(1+fob_buy_days/365*fin_rate)+BS{{r}}"),
        (f"{tag}_fob_p_hh", phh, f"TR {tag} DES for target margin, HH offer", PX,
         f"=(({cf}{{r}}+fob_margin)/{un}{{r}}+fob_hedge_hh*({H}+BD{{r}}*{G}))/(1-{FOB_F}-fob_hedge_hh*{G})"),
        (f"{tag}_fob_hh_const", hhc, f"TR {tag} HH constant for target (2026 $)", PX, f"=({phh}{{r}}-hh_slope*Q{{r}})/P{{r}}"),
        (f"{tag}_fob_p_br", pbr, f"TR {tag} DES for target margin, Brent offer", PX,
         f"=(({cf}{{r}}+fob_margin)/{un}{{r}}+{H}+BD{{r}}*{G})/(1-{FG})"),
        (f"{tag}_fob_br_slope", brs, f"TR {tag} Brent slope for target", PCT, f"={pbr}{{r}}/R{{r}}"),
        (f"{tag}_fob_pnl_hh", pnh, f"TR {tag} P&L at HH offer M$", MUSD,
         f"=(AE{{r}}*(1-{FOB_F}-fob_hedge_hh*{G})-fob_hedge_hh*({H}+BD{{r}}*{G}))*{un}{{r}}-{cf}{{r}}"),
        (f"{tag}_fob_pnl_br", pnb, f"TR {tag} P&L at Brent offer M$", MUSD,
         f"=(AF{{r}}*(1-{FG})-{H}-BD{{r}}*{G})*{un}{{r}}-{cf}{{r}}"),
    ]


FOB_COLS = FOB_SHARED + _fob_cols("base", 57, "AA", "Z") + _fob_cols("worst", 64, "AP", "AO") + [
    ("fob_guar_cost", "BS", "FOB supplier guarantee cost per cargo M$", MUSD,
     "=fob_guar*fob_guar_rate/COUNTIF($B:$B,B{r})"),
]
# ---- finance and shipping per cargo, $/MMBtu delivered (trader, 08-Dec-26) ---------------------
# Shipping = charter + fuel + port charges (TR capped) + EUA + straits / unload qty (boil-off not included).
# Finance  = BOTAS payment days on the pricing DES (breakeven / target, HH offer); FOB case adds the FOB
#            purchase finance and the supplier guarantee. IM funding stays with the hedging costs.
FS_COLS = [
    ("nwe_ship", "BT", "NWE (fair FOB) shipping", PX, "=V{r}/U{r}"),
    ("base_fin_be", "BU", "TR base finance (sale, at BE DES)", PX, "=AB{r}*pay_days/365*fin_rate"),
    ("base_ship", "BV", "TR base shipping", PX, "=(AA{r}-W{r}*qty-CC{r})/Z{r}"),
    ("worst_fin_be", "BW", "TR worst finance (sale, at BE DES)", PX, "=AQ{r}*pay_days/365*fin_rate"),
    ("worst_ship", "BX", "TR worst shipping", PX, "=(AP{r}-W{r}*qty-CC{r})/AO{r}"),
    ("base_fob_fin", "BY", "FOB base finance (sale + FOB purchase + guarantee)", PX,
     "=BF{r}*pay_days/365*fin_rate+(BD{r}*qty*fob_buy_days/365*fin_rate+BS{r})/Z{r}"),
    ("base_fob_ship", "BZ", "FOB base shipping", PX, "=(AA{r}-W{r}*qty-CC{r})/Z{r}"),
    ("worst_fob_fin", "CA", "FOB worst finance (sale + FOB purchase + guarantee)", PX,
     "=BM{r}*pay_days/365*fin_rate+(BD{r}*qty*fob_buy_days/365*fin_rate+BS{r})/AO{r}"),
    ("worst_fob_ship", "CB", "FOB worst shipping", PX, "=(AP{r}-W{r}*qty-CC{r})/AO{r}"),
]
# ---- insurance to BOTAS (trader, 09-Dec-26): in the TR cost (AA / AP), so in every price and P&L ---------
INS_COLS = [
    ("ins", "CC", "Insurance to BOTAS per cargo M$", MUSD, "=ins_cargo"),
    ("base_ins_px", "CD", "TR base insurance $/MMBtu", PX, "=CC{r}/Z{r}"),
    ("worst_ins_px", "CE", "TR worst insurance $/MMBtu", PX, "=CC{r}/AO{r}"),
]
COLS += FOB_COLS + FS_COLS + INS_COLS
COL = {k: col for k, col, *_ in COLS}
FOB_UNITS = {"fob_hh": "$/MMBtu", "fob_esc": "factor", "fob_px": "$/MMBtu", "fob_guar_cost": "M$"}
FOB_UNITS |= {k: "$/MMBtu" for k, *_ in FS_COLS + INS_COLS} | {"ins": "M$"}
FS_TITLE = "FINANCE & SHIPPING PER CARGO, $/MMBtu delivered (finance at the pricing DES, HH offer; shipping excl. boil-off)"
for _t in ("base", "worst"):
    FOB_UNITS |= {f"{_t}_fob_cost": "M$", f"{_t}_fob_p_hh": "$/MMBtu", f"{_t}_fob_hh_const": "$/MMBtu (2026 $)",
                  f"{_t}_fob_p_br": "$/MMBtu", f"{_t}_fob_br_slope": "% of Brent", f"{_t}_fob_pnl_hh": "M$",
                  f"{_t}_fob_pnl_br": "M$"}
FOB_HOT = {"fob_px", "base_fob_hh_const", "base_fob_br_slope", "worst_fob_hh_const", "worst_fob_br_slope",
           "base_fob_pnl_hh", "base_fob_pnl_br", "worst_fob_pnl_hh", "worst_fob_pnl_br"}


def fob_main_cells(r0: int, fs: dict, years: list[int], first: int, last: int) -> list[tuple]:
    """Main-sheet section for the FOB Sabine supply case: (ref, value, kind, number format).
    kind: head (navy, H:N), note, label, input (yellow), unit, colhead (green), hot (orange), out."""
    rng = lambda key: f"Cargoes!${COL[key]}${first}:${COL[key]}${last}"  # noqa: E731
    cells = [(f"H{r0}", "FOB SABINE SUPPLY (HH-linked, from 2030): price for a target margin per cargo", "head", None),
             (f"H{r0 + 1}", "Instead of buying at the NWE netback (above), lift FOB Sabine at slope x HH(load month) + constant "
                            "+ fee x accumulated inflation. Same voyage, ports and hedge inputs as above; finance on both the FOB purchase "
                            "and the BOTAS sale (financing rate above), plus the supplier guarantee cost.", "note", None)]
    inputs = [("FOB HH slope", fs["hh_slope"], "x HH", "fob_slope", PCT, "trader 07-Dec-26; HH = load month settlement"),
              ("FOB constant", fs["constant"], "$/MMBtu", "fob_const", N2, "trader 07-Dec-26"),
              ("FOB fee x accumulated inflation", fs["escalated_fee"], "$/MMBtu", "fob_fee", N2, "trader 07-Dec-26"),
              ("FOB fee inflation", fs["fee_inflation_pa"], "p.a.", "fob_infl", "0.0%", "DEFAULT: = US CPI projection"),
              ("FOB fee base year (factor 1.00)", fs["fee_base_year"], "", "fob_base", "0", "DEFAULT: first lifting year"),
              ("Target margin per cargo", fs["target_margin_musd"], "M$", "fob_margin", N2, "trader 07-Dec-26"),
              ("Buy-side finance days (FOB purchase)", fs["buy_finance_days"], "days", "fob_buy_days", "0",
               "FOB price x days/365 x financing rate; sale side: BOTAS price x payment days/365 x rate"),
              ("Hedge the HH offer? (1 = yes)", fs["hedge_hh_offer"], "", "fob_hedge_hh", "0",
               "DEFAULT 0: HH vs HH-linked FOB = natural hedge; Brent offer always hedged (buy HH, sell Brent)"),
              ("Guarantee posted to FOB supplier", fs["guarantee_musd"], "M$", "fob_guar", "#,##0", "trader 08-Dec-26"),
              ("Guarantee cost", fs["guarantee_fee_pa"], "p.a.", "fob_guar_rate", PCT,
               "trader 08-Dec-26; amount x rate a year, spread over the contract year's cargoes (Cargoes BS)")]
    names = {}
    r = r0 + 2
    for label, v, unit, name, fmt, note in inputs:
        cells += [(f"H{r}", label, "label", None), (f"I{r}", v, "input", fmt), (f"J{r}", unit, "unit", None),
                  (f"K{r}", note, "note", None)]
        names[name] = f"Main!$I${r}"
        r += 1
    r += 1
    res0 = r + 1
    cells += [(f"H{r}", "Result (flat over the term, qty-weighted)", "colhead", None), (f"I{r}", "=base_port", "colhead", None),
              (f"J{r}", "=worst_port", "colhead", None)]
    res = [("HH constant (2026 $) for target, at the typed HH slope",
            "SUMPRODUCT({t}_fob_p_hh-hh_slope*hh,{t}_unload)/SUMPRODUCT(cpi,{t}_unload)", PX, "hot"),
           ("Brent slope for target", "SUMPRODUCT({t}_fob_p_br,{t}_unload)/SUMPRODUCT(brent301,{t}_unload)", PCT, "hot"),
           ("DES price needed, HH offer, avg $/MMBtu", "SUMPRODUCT({t}_fob_p_hh,{t}_unload)/SUM({t}_unload)", PX, "out"),
           ("DES price needed, Brent offer, avg $/MMBtu", "SUMPRODUCT({t}_fob_p_br,{t}_unload)/SUM({t}_unload)", PX, "out"),
           ("FOB Sabine price, avg $/MMBtu", "AVERAGE(fob_px)", PX, "out"),
           ("P&L at the typed HH offer, per cargo M$", "AVERAGE({t}_fob_pnl_hh)", MUSD, "out"),
           ("P&L at the typed Brent offer, per cargo M$", "AVERAGE({t}_fob_pnl_br)", MUSD, "out"),
           ("Ref: NWE-netback breakeven HH constant", "{nwe_hh}", PX, "out"),
           ("Ref: NWE-netback breakeven Brent slope", "{nwe_br}", PCT, "out")]
    import re
    for i, (label, f, fmt, kind) in enumerate(res):
        rr = r + 1 + i
        cells.append((f"H{rr}", label, "hot_label" if kind == "hot" else "label_box", None))
        for col, t, ref in (("I", "base", "I"), ("J", "worst", "J")):
            frm = f.replace("{t}", t).replace("{nwe_hh}", f"{ref}8").replace("{nwe_br}", f"{ref}9")
            frm = re.sub(r"[A-Za-z_][A-Za-z0-9_]*",
                         lambda m: rng(m.group(0)) if m.group(0) in COL else m.group(0), frm)
            cells.append((f"{col}{rr}", "=" + frm, kind, fmt))
    r = r + 1 + len(res) + 1
    cells.append((f"H{r}", f"BY CONTRACT YEAR, base port, margin {fs['target_margin_musd']} M$/cargo", "head", None))
    heads = ["Contract year", "HH constant", "Brent slope", "Avg FOB $/MMBtu", "Avg HH load", "P&L HH offer M$",
             "P&L Brent offer M$", "Finance M$", "Voyage M$", "Insurance M$"]
    cells += [(f"{c}{r + 1}", h, "colhead", None) for c, h in zip("HIJKLMNOPQ", heads)]
    cyr, un = rng("cy"), rng("base_unload")
    for i, y in enumerate(years):
        rr, sel = r + 2 + i, f"({rng('cy')}=H{r + 2 + i})"
        cells += [(f"H{rr}", y, "year", "0"),
                  (f"I{rr}", f"=SUMPRODUCT({sel}*({rng('base_fob_p_hh')}-hh_slope*{rng('hh')})*{un})"
                             f"/SUMPRODUCT({sel}*{rng('cpi')}*{un})", "out", PX),
                  (f"J{rr}", f"=SUMPRODUCT({sel}*{rng('base_fob_p_br')}*{un})/SUMPRODUCT({sel}*{rng('brent301')}*{un})",
                   "out", PCT),
                  (f"K{rr}", f"=AVERAGEIFS({rng('fob_px')},{cyr},H{rr})", "out", PX),
                  (f"L{rr}", f"=AVERAGEIFS({rng('fob_hh')},{cyr},H{rr})", "out", N3),
                  (f"M{rr}", f"=SUMIFS({rng('base_fob_pnl_hh')},{cyr},H{rr})", "out", MUSD),
                  (f"N{rr}", f"=SUMIFS({rng('base_fob_pnl_br')},{cyr},H{rr})", "out", MUSD),
                  (f"O{rr}", f"=SUMPRODUCT({sel}*{rng('base_fob_fin')}*{un})", "out", MUSD),
                  (f"P{rr}", f"=SUMPRODUCT({sel}*{rng('base_fob_ship')}*{un})", "out", MUSD),
                  (f"Q{rr}", f"=SUMIFS({rng('ins')},{cyr},H{rr})", "out", MUSD)]
    rt = r + 2 + len(years)
    cells += [(f"H{rt}", "Total / flat", "hot_label", None), (f"I{rt}", f"=I{res0}", "hot", PX),
              (f"J{rt}", f"=I{res0 + 1}", "hot", PCT), (f"K{rt}", f"=AVERAGE({rng('fob_px')})", "hot", PX),
              (f"L{rt}", f"=AVERAGE({rng('fob_hh')})", "hot", N3),
              (f"M{rt}", f"=SUM(M{r + 2}:M{rt - 1})", "hot", MUSD), (f"N{rt}", f"=SUM(N{r + 2}:N{rt - 1})", "hot", MUSD),
              (f"O{rt}", f"=SUM(O{r + 2}:O{rt - 1})", "hot", MUSD), (f"P{rt}", f"=SUM(P{r + 2}:P{rt - 1})", "hot", MUSD),
              (f"Q{rt}", f"=SUM(Q{r + 2}:Q{rt - 1})", "hot", MUSD)]
    return cells, names
FIRST = 7          # row 5 headers, row 6 units

UNITS = {"n": "", "cy": "year", "label": "", "arrival": "date", "month_m": "month", "tr_sea": "days", "load": "date",
         "load_month": "month", "nwe_sea": "days", "nwe_month": "month", "ttf_nwe": "$/MMBtu", "nwe_disc": "$/MMBtu",
         "des_nwe": "$/MMBtu", "charter": "$/day", "esc": "factor", "cpi": "factor", "hh": "$/MMBtu",
         "brent301": "$/bbl", "fix_cost": "$/MMBtu", "nwe_rt": "days", "nwe_unload": "TBtu", "nwe_costs": "M$",
         "fair_fob": "$/MMBtu"}
for _t in ("base", "worst"):
    UNITS |= {f"{_t}_sea": "days", f"{_t}_rt": "days", f"{_t}_unload": "TBtu", f"{_t}_cost": "M$",
              f"{_t}_be_price": "$/MMBtu", f"{_t}_be_hh_const": "$/MMBtu (2026 $)", f"{_t}_be_brent_slope": "% of Brent",
              f"{_t}_cp_hh": "$/MMBtu", f"{_t}_cp_brent": "$/MMBtu", f"{_t}_fin_hh": "$/MMBtu", f"{_t}_fin_brent": "$/MMBtu",
              f"{_t}_im_hh": "$/MMBtu", f"{_t}_im_brent": "$/MMBtu", f"{_t}_pnl_hh": "M$", f"{_t}_pnl_brent": "M$"}


def write_workbook(path, inp, mt_inp, market, meta, offers, valuation):
    c, k, ports = mt_inp["cargo"], mt_inp["costs"], mt_inp["ports"]
    ts, pr, hg = inp["termsheet"], inp["pricing"], inp["hedging"]
    sched = schedule(ts)
    n, last = len(sched), FIRST + len(sched) - 1
    wb = Workbook()
    ws = wb.active
    ws.title = "Main"
    ws.sheet_view.showGridLines = False
    for col, w in {"A": 2, "B": 30, "C": 14, "D": 10, "E": 30, "F": 3, "G": 3, "H": 36, "I": 13, "J": 13,
                   "K": 13, "L": 13, "M": 13, "N": 13, "O": 13}.items():
        ws.column_dimensions[col].width = w
    _cell(ws, "B2", "BOTAS LONG-TERM DES TÜRKIYE (HH / Brent) - Base Case", F_TITLE)
    _cell(ws, "B3", "USGC (Sabine) to Türkiye DES vs equivalent DES NWE + shipping; supply at fair FOB; "
                    "hedged 24 months ahead: buy TTF, sell HH / Brent futures", F_BOLD)
    _cell(ws, "B4", "Valuation (market data as of)")
    _cell(ws, "C4", valuation, F_BOLD, fmt=DATE)
    _cell(ws, "E4", "Termsheet 25-Nov-26: Jan-32 to Dec-41, 10 cargoes/yr", F_NOTE)

    def head(r, title):
        _cell(ws, f"B{r}", title, F_HEAD, fill=NAVY)
        for col in "CDE":
            ws[f"{col}{r}"].fill = NAVY

    def inp_row(r, label, value, unit, name, fmt=None, note=None):
        _cell(ws, f"B{r}", label)
        _cell(ws, f"C{r}", value, F_BOLD, fill=YELLOW, fmt=fmt, border=BOX)
        _cell(ws, f"D{r}", unit)
        if note:
            _cell(ws, f"E{r}", note, F_NOTE)
        if name:
            _name(wb, name, f"Main!$C${r}")

    r = 6
    head(r, "OFFER")
    blocks = [
        [("HH slope (XX%)", pr["hh_slope"], "x HH", "hh_slope", PCT, "typed; sheet solves the constant"),
         ("HH constant YY+ZZ (2026 $)", offers["hh_const"], "$/MMBtu", "hh_const", N2, "escalated by US CPIy/CPI0"),
         ("Brent slope X%", offers["brent_slope"], "x Brent", "brent_slope", PCT, "CP = X% Brent (3,0,1)"),
         ("Target margin per cargo", k["target_margin_musd"], "M$", "margin", N2, "in every breakeven"),
         ("Base discharge port", ts["base_port"], "", "base_port", None, "termsheet: Marmaraereğlisi"),
         ("Worst-case discharge port", mt_inp["worst_port"], "", "worst_port", None, "switch ≥15 d before window"),
         ("NWE reference port", mt_inp["nwe_port"], "", "nwe_port", None, "equivalent NWE sale")],
        "CARGO & SHIP",
        [("Load Qty", c["load_qty_tbtu"], "TBtu", "qty", N2, "as MT / FOB US"),
         ("CF Value", c["conversion_mmbtu_per_m3"], "MMBtu/m3", "conv", N2, None),
         ("Vessel Size", c["vessel_capacity_m3"], "cbm", "vessel_m3", "#,##0", None),
         ("Fill ratio", c["fill_ratio"], "", "fill_ratio", N3, None),
         ("Laden Boil Off", c["laden_boiloff_per_day"], "/day", "bo_laden", "0.000%", None),
         ("Ballast Boil Off", c["ballast_boiloff_per_day"], "/day", "bo_ballast", "0.000%", None),
         ("Speed", c["speed_knots"], "knots", "speed", "0.0", None),
         ("Days at Port (round trip)", c["port_days"], "days", "port_days", "0", None),
         ("FO Cost", round(meta["fuel"], 2), "USD/MT", "fo_price", "#,##0.00", meta["fuel_label"]),
         ("Consumption", c["fo_consumption_t_per_day"], "MT/Day", "fo_cons", "0", None)],
        "COSTS, FINANCE & HEDGING",
        [("Sabine Pass port charges", k["sabine_port_charges_musd"], "M$", "sabine_chg", N3, None),
         ("Gate EUA per cargo", k["gate_eua_musd"], "M$", "gate_eua", N3, "2027 $, escalated with inflation"),
         ("Türkiye EUA per cargo", k["turkey_eua_musd"], "M$", "tr_eua", N3, None),
         ("Seller port charge cap (TR)", ts["port_charge_cap_musd"], "M$", "cap", N3, "trader 07-Dec-26: flat, NOT escalated"),
         ("Annual inflation: ports & EUA", k["inflation_pa"], "", "infl", "0.0%", None),
         ("Inflation base year", k["inflation_base_year"], "", "infl_base", "0", None),
         ("US CPI projection", pr["us_cpi_pa"], "p.a.", "us_cpi", "0.0%", "DEFAULT; HH constant escalation"),
         ("CPI0 year", ts["cpi0_year"], "", "cpi0_year", "0", "termsheet: CPI0 = 2026 average"),
         ("Payment days (BOTAS)", k["payment_days"], "days", "pay_days", "0", "finance = price x days/365 x rate"),
         ("Financing rate", k["finance_rate"], "p.a.", "fin_rate", PCT, None),
         ("Hedging fee per leg", hg["fee_per_leg_usd_mmbtu"], "$/MMBtu", "hedge_fee", N3, "DEFAULT; bid-offer + fees"),
         ("Hedge legs", hg["legs"], "", "hedge_legs", "0", "buy TTF (purchase), sell HH/Brent (sale)"),
         ("IM, % of notional per leg", hg["im_pct_of_notional"], "", "im_pct", "0%", "DEFAULT"),
         ("IM funding rate", hg["funding_rate"], "p.a.", "fund_rate", PCT, "DEFAULT"),
         ("Hedge months before delivery", hg["hedge_months_before_delivery"], "months", "hedge_m", "0",
          "IM held this long"),
         ("Unload range min", ts["unload_range_tbtu"][0], "TBtu", "unl_min", N2, None),
         ("Unload range max", ts["unload_range_tbtu"][1], "TBtu", "unl_max", N2, None)],
    ]
    for blk in blocks:
        if isinstance(blk, str):
            r += 2
            head(r, blk)
            continue
        for label, v, unit, name, fmt, note in blk:
            r += 1
            inp_row(r, label, v, unit, name, fmt, note)
    # Ports table
    r += 3
    head(r, "PORTS (from Sabine Pass)")
    for col, h in zip("BCDE", ["Port", "Distance nm", "Port charges M$", "Straits/canal M$"]):
        _cell(ws, f"{col}{r + 1}", h, F_WHITE, fill=GREEN, border=BOX, align="center")
    p1 = r + 2
    for i, p in enumerate(ports):
        rr = p1 + i
        _cell(ws, f"B{rr}", p, F_BOLD, border=BOX)
        _cell(ws, f"C{rr}", ports[p]["distance_nm"], fill=YELLOW, fmt="#,##0", border=BOX)
        _cell(ws, f"D{rr}", ports[p]["port_charges_musd"], fill=YELLOW, fmt=N3, border=BOX)
        _cell(ws, f"E{rr}", ports[p]["straits_musd"], fill=YELLOW, fmt=N3, border=BOX)
    p2 = p1 + len(ports) - 1
    for name, col in (("port_names", "B"), ("port_dist", "C"), ("port_chg", "D"), ("port_straits", "E")):
        _name(wb, name, f"Main!${col}${p1}:${col}${p2}")
    _cell(ws, f"B{p2 + 1}", "Sources as in the MT workbook; Dortyol distance is an estimate (T15).", F_NOTE)
    dv = DataValidation(type="list", formula1=f"=$B${p1 + 1}:$B${p2}")
    ws.add_data_validation(dv)
    dv.add("C11")
    dv.add("C12")

    # Freight: yearly averages (input) x monthly shape (trader, 07-Dec-26)
    mk = inp["market"]
    yearly, sv = mk["freight_yearly_avg_usd_day"], mk["freight_shape_usd_day"]
    f0 = p2 + 3
    head(f0, "FREIGHT: CHARTER $/d BY LOAD MONTH")
    _cell(ws, f"B{f0 + 1}", "Charter $/d = yearly average (yellow) x monthly shape; feeds MarketData charter column.", F_NOTE)

    def fheads(rr, heads):
        for col, h in zip("BCD", heads):
            _cell(ws, f"{col}{rr}", h, F_WHITE, fill=GREEN, border=BOX, align="center")

    fheads(f0 + 2, ["Year", "Avg $/d", "Source"])
    y1 = f0 + 3
    for i, (y, v) in enumerate(sorted(yearly.items())):
        rr = y1 + i
        _cell(ws, f"B{rr}", int(y), F_BOLD, fmt="0", border=BOX, align="center")
        _cell(ws, f"C{rr}", float(v), F_BOLD, YELLOW, "#,##0", BOX)
        _cell(ws, f"D{rr}", "DEFAULT: owned vessel 84,000 $/d; type the yearly average", F_NOTE)
    _name(wb, "frt_year", f"Main!$B${y1}:$B${rr}")
    _name(wb, "frt_avg", f"Main!$C${y1}:$C${rr}")
    fheads(rr + 2, ["Month", "Shape", "Source"])
    s1 = rr + 3
    for i, mo in enumerate(mt.MONTHS):
        _cell(ws, f"B{s1 + i}", mo, F_BOLD, border=BOX, align="center")
        _cell(ws, f"C{s1 + i}", sv[i] / (sum(sv) / 12), F_BOLD, YELLOW, "0.0000", BOX)
    _cell(ws, f"D{s1}", mk["freight_shape_label"], F_NOTE)
    _cell(ws, f"D{s1 + 1}", "Overwrite to use another shape; keep the 12 factors averaging 1.", F_NOTE)
    _cell(ws, f"B{s1 + 12}", "Avg", F_BOLD, border=BOX, align="center")
    _cell(ws, f"C{s1 + 12}", f"=AVERAGE(C{s1}:C{s1 + 11})", F_BOLD, fmt="0.0000", border=BOX)
    _cell(ws, f"D{s1 + 12}", "must be 1.0000, or the yearly averages are not met", F_NOTE)
    _name(wb, "frt_shape", f"Main!$C${s1}:$C${s1 + 11}")

    # Insurance to BOTAS (trader, 09-Dec-26)
    i0 = s1 + 14
    head(i0, "INSURANCE TO BOTAS")
    ins = inp["insurance"]
    arr, unr = f"Cargoes!$D${FIRST}:$D${last}", f"Cargoes!$Z${FIRST}:$Z${last}"
    inp_row(i0 + 1, "Insurance amount", ins["amount_musd"], "M$", "ins_amt", "#,##0", "trader 09-Dec-26")
    inp_row(i0 + 2, "Insurance cost", ins["rate_pa"], "p.a.", "ins_rate", "0.00%", "trader 09-Dec-26")
    inp_row(i0 + 3, "Deal signing date", pd.Timestamp(ins["signing_date"]).to_pydatetime(), "", "ins_sign", DATE,
            "DEFAULT: type the signing date")
    for j, (label, f, unit, name, fmt, note) in enumerate([
            ("Last cargo arrival", f"=MAX({arr})", "", None, DATE, "insured until the last cargo"),
            ("Insured period", f"=(C{i0 + 4}-ins_sign)/365", "years", None, N2, None),
            ("Total insurance cost", f"=ins_amt*ins_rate*C{i0 + 5}", "M$", None, MUSD, "no discounting"),
            ("Insurance per cargo", f"=C{i0 + 6}/COUNT({arr})", "M$", "ins_cargo", MUSD,
             "spread evenly; in every cargo's TR cost (Cargoes AA / AP, CC)"),
            ("Insurance, avg $/MMBtu (base port)", f"=ins_cargo/AVERAGE({unr})", "$/MMBtu", None, PX, None)]):
        rr = i0 + 4 + j
        _cell(ws, f"B{rr}", label)
        _cell(ws, f"C{rr}", f, F_BOLD, fill=ORANGE if name else None, fmt=fmt, border=BOX)
        _cell(ws, f"D{rr}", unit)
        if note:
            _cell(ws, f"E{rr}", note, F_NOTE)
        if name:
            _name(wb, name, f"Main!$C${rr}")

    # Results
    rng = lambda key: f"Cargoes!${COL[key]}${FIRST}:${COL[key]}${last}"  # noqa: E731
    _cell(ws, "H6", f"RESULTS ({n} cargoes, flat over the term)", F_HEAD, fill=NAVY)
    for col in "IJ":
        ws[f"{col}6"].fill = NAVY
    _cell(ws, "I7", "=base_port", F_WHITE, fill=GREEN, border=BOX, align="center")
    _cell(ws, "J7", "=worst_port", F_WHITE, fill=GREEN, border=BOX, align="center")
    res = [
        ("BE HH constant (2026 $) at the typed slope", "SUMPRODUCT({be}-hh_slope*{hh},{un})/SUMPRODUCT({cpi},{un})", PX, ORANGE),
        ("BE Brent slope", "SUMPRODUCT({be},{un})/SUMPRODUCT({br},{un})", PCT, ORANGE),
        ("BE DES price, avg $/MMBtu", "SUMPRODUCT({be},{un})/SUM({un})", PX, None),
        ("P&L at HH offer, total M$", "SUM({phh})", MUSD, ORANGE),
        ("P&L at Brent offer, total M$", "SUM({pbr})", MUSD, ORANGE),
        ("Cargoes with P&L < 0 (HH)", 'COUNTIF({phh},"<0")', "0", None),
        ("Cargoes with P&L < 0 (Brent)", 'COUNTIF({pbr},"<0")', "0", None),
        ("Finance + IM share of price (f+g)", FG, PCT, None),
    ]
    for i, (label, f, fmt, fill) in enumerate(res):
        rr = 8 + i
        _cell(ws, f"H{rr}", label, F_BOLD if fill else F_BASE, fill=fill, border=BOX)
        for col, tag in (("I", "base"), ("J", "worst")):
            frm = "=" + f.format(be=rng(f"{tag}_be_price"), un=rng(f"{tag}_unload"), hh=rng("hh"), cpi=rng("cpi"),
                                 br=rng("brent301"), phh=rng(f"{tag}_pnl_hh"), pbr=rng(f"{tag}_pnl_brent"))
            _cell(ws, f"{col}{rr}", frm, F_BOLD if fill else F_BASE, fill=fill, fmt=fmt, border=BOX)
    _cell(ws, "H16", "Flat = one HH constant / Brent slope over all cargoes with total P&L 0 vs the fair FOB "
                     "(no discounting).", F_NOTE)

    # By contract year
    _cell(ws, "H18", "BY CONTRACT YEAR (Jan-Dec), base port", F_HEAD, fill=NAVY)
    for col in "IJKLMNOPQ":
        ws[f"{col}18"].fill = NAVY
    heads = ["Contract year", "Cargoes", "BE HH const", "BE Brent slope", "P&L HH M$", "P&L Brent M$", "Avg TTF NWE",
             "Finance M$", "Voyage M$", "Insurance M$"]
    for col, h in zip("HIJKLMNOPQ", heads):
        _cell(ws, f"{col}19", h, F_WHITE, fill=GREEN, border=BOX, align="center")
    cyr = rng("cy")
    years = list(range(ts["first_year"], ts["last_year"] + 1))
    for i, y in enumerate(years):
        rr = 20 + i
        sel = f"({cyr}=H{rr})"
        _cell(ws, f"H{rr}", y, F_BOLD, border=BOX, align="center")
        _cell(ws, f"I{rr}", f"=COUNTIF({cyr},H{rr})", border=BOX, fmt="0")
        _cell(ws, f"J{rr}", f"=SUMPRODUCT({sel}*({rng('base_be_price')}-hh_slope*{rng('hh')})*{rng('base_unload')})"
                            f"/SUMPRODUCT({sel}*{rng('cpi')}*{rng('base_unload')})", border=BOX, fmt=PX)
        _cell(ws, f"K{rr}", f"=SUMPRODUCT({sel}*{rng('base_be_price')}*{rng('base_unload')})"
                            f"/SUMPRODUCT({sel}*{rng('brent301')}*{rng('base_unload')})", border=BOX, fmt=PCT)
        _cell(ws, f"L{rr}", f"=SUMIFS({rng('base_pnl_hh')},{cyr},H{rr})", border=BOX, fmt=MUSD)
        _cell(ws, f"M{rr}", f"=SUMIFS({rng('base_pnl_brent')},{cyr},H{rr})", border=BOX, fmt=MUSD)
        _cell(ws, f"N{rr}", f"=AVERAGEIFS({rng('ttf_nwe')},{cyr},H{rr})", border=BOX, fmt=N3)
        _cell(ws, f"O{rr}", f"=SUMPRODUCT({sel}*{rng('base_fin_be')}*{rng('base_unload')})", border=BOX, fmt=MUSD)
        _cell(ws, f"P{rr}", f"=SUMPRODUCT({sel}*{rng('base_ship')}*{rng('base_unload')})", border=BOX, fmt=MUSD)
        _cell(ws, f"Q{rr}", f"=SUMIFS({rng('ins')},{cyr},H{rr})", border=BOX, fmt=MUSD)
    rt = 20 + len(years)
    _cell(ws, f"H{rt}", "Total / flat", F_BOLD, fill=ORANGE, border=BOX)
    _cell(ws, f"I{rt}", f"=SUM(I20:I{rt - 1})", F_BOLD, ORANGE, "0", BOX)
    _cell(ws, f"J{rt}", "=I8", F_BOLD, ORANGE, PX, BOX)
    _cell(ws, f"K{rt}", "=I9", F_BOLD, ORANGE, PCT, BOX)
    _cell(ws, f"L{rt}", f"=SUM(L20:L{rt - 1})", F_BOLD, ORANGE, MUSD, BOX)
    _cell(ws, f"M{rt}", f"=SUM(M20:M{rt - 1})", F_BOLD, ORANGE, MUSD, BOX)
    _cell(ws, f"N{rt}", f"=AVERAGE({rng('ttf_nwe')})", F_BOLD, ORANGE, N3, BOX)
    _cell(ws, f"O{rt}", f"=SUM(O20:O{rt - 1})", F_BOLD, ORANGE, MUSD, BOX)
    _cell(ws, f"P{rt}", f"=SUM(P20:P{rt - 1})", F_BOLD, ORANGE, MUSD, BOX)
    _cell(ws, f"Q{rt}", f"=SUM(Q20:Q{rt - 1})", F_BOLD, ORANGE, MUSD, BOX)

    # Selected cargo: template P&L block, base port
    s0 = rt + 3
    _cell(ws, f"H{s0}", "SELECTED CARGO (template P&L block, base port)", F_HEAD, fill=NAVY)
    for col in "IJK":
        ws[f"{col}{s0}"].fill = NAVY
    _cell(ws, f"H{s0 + 1}", f"Cargo # (1-{n})")
    _cell(ws, f"I{s0 + 1}", 1, F_BOLD, YELLOW, "0", BOX)
    _name(wb, "sel", f"Main!$I${s0 + 1}")
    dv2 = DataValidation(type="whole", operator="between", formula1="1", formula2=str(n))
    ws.add_data_validation(dv2)
    dv2.add(f"I{s0 + 1}")
    _cell(ws, f"J{s0 + 1}", f"=INDEX({rng('label')},sel)", F_BOLD)
    for col, h in zip("IJKL", ["USGC → NWE (fair FOB)", "→ TR, HH offer", "→ TR, Brent offer", "unit"]):
        _cell(ws, f"{col}{s0 + 2}", h, F_WHITE, fill=GREEN, border=BOX, align="center")

    def pk(key):
        return f"INDEX({rng(key)},sel)"

    blk = [
        ("Load Qty", "=qty", "=qty", "=qty", "TBtu", N3),
        ("Purchase Price (fair FOB)", f"={pk('fair_fob')}", f"={pk('fair_fob')}", f"={pk('fair_fob')}", "$/MMBtu", PX),
        ("Indexation", "TTF", "HH (M-1)", "Brent (3,0,1)", "", None),
        ("Index Price", f"={pk('ttf_nwe')}", f"={pk('hh')}", f"={pk('brent301')}", "$/MMBtu | $/bbl", PX),
        ("Slope", "=1", "=hh_slope", "=brent_slope", "", PCT),
        ("Premium (+)/discount (-)", f"={pk('nwe_disc')}", f"=hh_const*{pk('cpi')}", "=0", "$/MMBtu", PX),
        ("Selling Price", "=I{ix}*I{sl}+I{pm}", "=J{ix}*J{sl}+J{pm}", "=K{ix}*K{sl}+K{pm}", "$/MMBtu", PX),
        ("Finance Costs (-)", "=0", "=-J{sp}*pay_days/365*fin_rate", "=-K{sp}*pay_days/365*fin_rate", "$/MMBtu", PX),
        ("Hedging Costs (-)", "=0", f"=-{H}", f"=-{H}", "$/MMBtu", PX),
        ("IM Costs (-)", "=0", f"=-(J{{sp}}+{pk('ttf_nwe')})*{G}", f"=-(K{{sp}}+{pk('ttf_nwe')})*{G}", "$/MMBtu", PX),
        ("Unload Qty", f"={pk('nwe_unload')}", f"={pk('base_unload')}", f"={pk('base_unload')}", "TBtu", N3),
        ("Freight + ports + insurance (total)", f"={pk('nwe_costs')}", f"={pk('base_cost')}-{pk('fair_fob')}*qty",
         f"={pk('base_cost')}-{pk('fair_fob')}*qty", "M$", MUSD),
        ("Revenue net of costs above", "=(I{sp}+I{fi}+I{hd}+I{im})*I{un}", "=(J{sp}+J{fi}+J{hd}+J{im})*J{un}",
         "=(K{sp}+K{fi}+K{hd}+K{im})*K{un}", "M$", MUSD),
        ("Purchase cost", "=I{pp}*I{q}", "=J{pp}*J{q}", "=K{pp}*K{q}", "M$", MUSD),
        ("Margin (P&L)", "=I{rv}-I{pc}-I{fc}", "=J{rv}-J{pc}-J{fc}", "=K{rv}-K{pc}-K{fc}", "M$", MUSD),
    ]
    b0 = s0 + 3
    idx = {lab: b0 + i for i, (lab, *_) in enumerate(blk)}
    refs = dict(ix=idx["Index Price"], sl=idx["Slope"], pm=idx["Premium (+)/discount (-)"], sp=idx["Selling Price"],
                fi=idx["Finance Costs (-)"], hd=idx["Hedging Costs (-)"], im=idx["IM Costs (-)"],
                un=idx["Unload Qty"], pp=idx["Purchase Price (fair FOB)"], q=idx["Load Qty"],
                rv=idx["Revenue net of costs above"], pc=idx["Purchase cost"], fc=idx["Freight + ports + insurance (total)"])
    for lab, fi, fj, fk, unit, fmt in blk:
        rr = idx[lab]
        hot = lab == "Margin (P&L)"
        _cell(ws, f"H{rr}", lab, F_BOLD if hot else F_BASE, fill=ORANGE if hot else None, border=BOX)
        for col, f in zip("IJK", (fi, fj, fk)):
            _cell(ws, f"{col}{rr}", f.format(**refs) if isinstance(f, str) and f.startswith("=") else f,
                  F_BOLD if hot else F_BASE, fill=ORANGE if hot else None, fmt=fmt, border=BOX)
        _cell(ws, f"L{rr}", unit)
    _cell(ws, f"H{b0 + len(blk)}", "The Brent index price is in $/bbl; the slope turns it into $/MMBtu.", F_NOTE)

    # FOB Sabine supply case (trader, 07-Dec-26)
    fcells, fnames = fob_main_cells(b0 + len(blk) + 3, inp["fob_supply"], years, FIRST, last)
    write_fob_main(ws, fcells)
    for name, ref in fnames.items():
        _name(wb, name, ref)

    # Cargoes
    wc = wb.create_sheet("Cargoes")
    wc.sheet_view.showGridLines = False
    _cell(wc, "A1", "P&L PER CARGO - BOTAS LT DES Türkiye (every column is a formula on Main / MarketData)", F_TITLE)
    _cell(wc, "A2", "BE DES = ((TR costs incl. fair FOB + margin) / TR unload + hedge fee + TTF x IM) / (1 - finance - IM).  "
                    "HH constant = (BE - slope x HH) / CPI adj.  Brent slope = BE / Brent(3,0,1).", F_NOTE)
    for a, b, title, fill in (("A", "S", "SCHEDULE & MARKET", NAVY), ("T", "W", "USGC → NWE (fair FOB)", GREEN),
                              ("X", "AL", "USGC → TÜRKIYE BASE PORT", NAVY), ("AM", "BA", "USGC → TÜRKIYE WORST PORT", GREEN),
                              ("BB", "BS", "ALTERNATIVE: FOB SABINE HH-LINKED → TÜRKIYE (base BE:BK, worst BL:BR, guarantee BS)", NAVY),
                              ("BT", "CB", FS_TITLE, GREEN), ("CC", "CE", "INSURANCE TO BOTAS", NAVY)):
        wc.merge_cells(f"{a}4:{b}4")
        _cell(wc, f"{a}4", title, F_WHITE, fill=fill, align="center")
    for key, col, h, fmt, f in COLS:
        _cell(wc, f"{col}5", h, F_WHITE, fill=GREEN, border=BOX, align="wrap")
        _cell(wc, f"{col}6", (UNITS | FOB_UNITS)[key], F_BOLD, fill=PatternFill("solid", fgColor="D9E1F2"), border=BOX, align="center")
        wc.column_dimensions[col].width = 11
    wc.row_dimensions[5].height = 36
    hot_keys = {"fair_fob", "base_be_price", "base_be_hh_const", "base_be_brent_slope", "base_pnl_hh", "base_pnl_brent",
                "worst_be_hh_const", "worst_be_brent_slope", "worst_pnl_hh", "worst_pnl_brent"} | FOB_HOT
    for i, w in enumerate(sched):
        rr = FIRST + i
        static = {"n": i + 1, "cy": w["cy"], "label": w["label"], "arrival": w["arrival"].to_pydatetime()}
        for key, col, h, fmt, f in COLS:
            v = static[key] if key in static else f.format(r=rr)
            _cell(wc, f"{col}{rr}", v, F_BOLD if key in hot_keys else F_BASE,
                  fill=ORANGE if key in hot_keys else None, fmt=fmt, border=BOX)
    for key in ("base_pnl_hh", "base_pnl_brent", "worst_pnl_hh", "worst_pnl_brent", "base_fob_pnl_hh", "base_fob_pnl_br",
                "worst_fob_pnl_hh", "worst_fob_pnl_br"):
        wc.conditional_formatting.add(f"{COL[key]}{FIRST}:{COL[key]}{last}",
                                      CellIsRule(operator="lessThan", formula=["0"], font=Font(color="C00000", bold=True)))

    # MarketData
    wm = wb.create_sheet("MarketData")
    wm.sheet_view.showGridLines = False
    _cell(wm, "A1", "MARKET DATA", F_TITLE)
    _cell(wm, "A2", f"TTF: {meta['ttf']}", F_NOTE)
    _cell(wm, "A3", f"HH: {meta['hh']}.  Brent: {meta['brent']}", F_NOTE)
    _cell(wm, "A4", f"NWE: {meta['nwe']}.  Freight: {meta['freight']}.  Yellow = you may overwrite.", F_NOTE)
    heads = ["Month", "TTF $/MMBtu", "TTF source", "HH $/MMBtu", "HH source", "Brent $/bbl", "Brent source",
             "NWE disc", "Charter $/d"]
    for j, h in enumerate(heads):
        _cell(wm, f"{gl(j + 1)}5", h, F_WHITE, fill=GREEN, border=BOX, align="center")
    for i, (m, row) in enumerate(market.iterrows()):
        rr = 6 + i
        vals = [(m.to_pydatetime(), MONTH, None), (row["ttf"], N3, YELLOW), (row["ttf_source"], None, None),
                (row["hh"], N3, YELLOW), (row["hh_source"], None, None), (row["brent"], N2, YELLOW),
                (row["brent_source"], None, None), (row["nwe"], N3, YELLOW),
                (f"=INDEX(frt_avg,MATCH(YEAR(A{rr}),frt_year,0))*INDEX(frt_shape,MONTH(A{rr}))", "#,##0", None)]
        for j, (v, fmt, fill) in enumerate(vals):
            _cell(wm, f"{gl(j + 1)}{rr}", float(v) if isinstance(v, (int, float)) else v, fill=fill, fmt=fmt, border=BOX)
    ml = 6 + len(market) - 1
    for name, col in (("mkt_month", "A"), ("mkt_ttf", "B"), ("mkt_hh", "D"), ("mkt_brent", "F"), ("mkt_nwe", "H"),
                      ("mkt_charter", "I")):
        _name(wb, name, f"MarketData!${col}$6:${col}${ml}")
    for col, w in zip("ABCDEFGHI", (9, 10, 28, 10, 28, 10, 28, 9, 10)):
        wm.column_dimensions[col].width = w

    # Notes
    wn = wb.create_sheet("Notes")
    wn.column_dimensions["A"].width = 150
    notes = [
        ("METHOD", True),
        ("As the MT workbook: supply at the fair FOB Sabine (DES NWE at Gate netback); BOTAS breakeven = that FOB plus the "
         "Türkiye voyage, Türkiye port charges capped at 0.35 M$ flat (not escalated, trader 07-Dec-26), finance on the "
         "sale price (payment days x rate).", False),
        ("Hedge (trader, 02-Dec-26): buy TTF futures against the TTF-linked purchase and sell HH or Brent futures against the sale, 24 months before delivery. Hedging fee per leg x 2 legs "
         "per MMBtu sold; IM = IM % x (TTF + CP) x funding rate x 2 years per MMBtu sold.", False),
        ("HH: CP = slope x HH final settlement of the month before the unloading month + constant x CPIy/CPI0 "
         "(CPIy = year before the contract year, CPI0 = 2026; projected at the US CPI input).", False),
        ("Brent: CP = slope x average of the three months before the unloading month (3,0,1), rounded to 2 dp; "
         "monthly futures settlements stand in for the BRICE monthly averages.", False),
        ("Curves: Bloomberg settlements as far as quoted, then S&P Global Nov-26 annual nominal outlook shaped by the last "
         "full forward year. NWE -0.50 flat. Freight = yearly averages on Main (default 84,000 $/d owned vessel) x Spark30FFA "
         "Cal-28 monthly shape (trader, 07-Dec-26). Fuel oil spot.", False),
        ("FOB Sabine supply (trader, 07-Dec-26), Main section below the selected cargo and Cargoes BB:BR: instead of the NWE "
         "netback, buy FOB Sabine at slope x HH(load month) + constant + fee x (1 + fee inflation)^(load year - base year); "
         "same voyage, ports (capped); finance on both sides: FOB price x buy days/365 x rate and BOTAS price x "
         "payment days/365 x rate; solve the HH constant / Brent slope that earns the target margin per cargo. "
         "Hedge: HH offer unhedged by default (natural hedge vs the HH-linked FOB; switch on Main); Brent offer hedged "
         "buy HH / sell Brent: fee x legs + IM on (FOB + CP). Guarantee to the FOB supplier (trader, 08-Dec-26): amount x "
         "cost p.a., spread evenly over each contract year's cargoes, added to the FOB case cost.", False),
        ("Finance & shipping per cargo (Cargoes BT:CB, trader 08-Dec-26), $/MMBtu delivered: shipping = charter + fuel + "
         "port charges (TR capped) + EUA + straits / unload qty, boil-off not included; finance = BOTAS payment days x rate "
         "on the pricing DES (breakeven, or FOB-case target with the HH offer), plus in the FOB case the FOB purchase "
         "finance and the guarantee. IM funding is shown with the hedging costs, not here. Main yearly tables: x unload "
         "qty, summed per contract year (M$).", False),
        ("Insurance to BOTAS (trader, 09-Dec-26): amount x cost p.a. x years from signing to the last cargo's arrival "
         "(Main, INSURANCE TO BOTAS), spread evenly over the cargoes (Cargoes CC) and added to the TR cost (AA / AP), so it "
         "is in the NWE-netback breakeven, the FOB Sabine target price and every P&L; not in the shipping columns. "
         "Signing date is a DEFAULT until confirmed.", False),
        ("", False),
        ("ASSUMPTIONS TO CONFIRM (Marti, 02-Dec-26)", True),
        ("L1  Slots: Jan (8th, 23rd), Feb, Mar, Apr, Jun, Aug, Oct, Nov, Dec on the 15th. 6 of 10 in Nov-Mar.", False),
        ("L2  HH slope 115% typed; US CPI 2.5%/yr.", False),
        ("L3  Hedging fee 0.05 $/MMBtu per leg; IM 15% of notional per leg funded at 4% for 24 months.", False),
        ("L4  The S&P outlook is a view, not a tradeable forward; beyond Nov-34 (TTF), Dec-39 (HH), Mar-40 (Brent) "
         "the hedge cannot be placed at these levels.", False),
        ("Plus the MT items: arrival dates, port CPI, Dortyol estimate, Etki/Egegaz at Aliaga, Gate EUA 0.35 M$ in 2027 escalated at 2.5%/yr, "
         "Dardanelles 0.", False),
        ("", False),
        ("TERMS NOT PRICED", True),
        ("BOTAS diversion to Europe / Morocco / Libya / Egypt (35 days); seller's right to drop one summer cargo a year; "
         "volume tolerance; discounting; BOTAS open-credit risk.", False),
    ]
    for i, (t, b) in enumerate(notes):
        _cell(wn, f"A{i + 1}", t, F_BOLD if b else F_BASE)
    wb.active = 0
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)


def write_fob_main(ws, cells):
    for ref, v, kind, fmt in cells:
        if kind == "head":
            _cell(ws, ref, v, F_HEAD, fill=NAVY)
            for col in "IJKLMNOPQ":
                ws[f"{col}{ref[1:]}"].fill = NAVY
        elif kind == "note":
            _cell(ws, ref, v, F_NOTE)
        elif kind in ("label", "unit"):
            _cell(ws, ref, v)
        elif kind == "label_box":
            _cell(ws, ref, v, border=BOX)
        elif kind == "hot_label":
            _cell(ws, ref, v, F_BOLD, fill=ORANGE, border=BOX)
        elif kind == "input":
            _cell(ws, ref, v, F_BOLD, fill=YELLOW, fmt=fmt, border=BOX)
        elif kind == "colhead":
            _cell(ws, ref, v, F_WHITE, fill=GREEN, border=BOX, align="center")
        elif kind == "year":
            _cell(ws, ref, v, F_BOLD, fmt=fmt, border=BOX, align="center")
        elif kind == "hot":
            _cell(ws, ref, v, F_BOLD, fill=ORANGE, fmt=fmt, border=BOX)
        else:
            _cell(ws, ref, v, fmt=fmt, border=BOX)


def excel_values(path: Path, n: int) -> pd.DataFrame:
    import xlwings as xw
    app = xw.App(visible=False, add_book=False)
    try:
        app.display_alerts = False
        book = app.books.open(str(path))
        app.api.CalculateFull()
        book.save()
        data = book.sheets["Cargoes"].range(f"A{FIRST}:{COLS[-1][1]}{FIRST + n - 1}").value
        main = book.sheets["Main"].range("I8:J9").value
        book.close()
    finally:
        app.quit()
    frame = pd.DataFrame(data, columns=[k for k, *_ in COLS]).set_index("n")
    frame.index = frame.index.astype(int)
    frame.attrs["main"] = main
    return frame


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-excel", action="store_true")
    ap.add_argument("--market-csv", type=Path)
    a = ap.parse_args(argv)
    inp = yaml.safe_load((HERE / "inputs.yaml").read_text(encoding="utf-8"))
    mt_inp = yaml.safe_load((HERE / inp["mt_inputs"]).resolve().read_text(encoding="utf-8"))
    valuation = date.today()
    stem = f"BOTAS_LT_DES_Turkey_{valuation:%Y-%m-%d}"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if a.market_csv:
        market = pd.read_csv(a.market_csv, parse_dates=["month"]).set_index("month")
        meta = yaml.safe_load(a.market_csv.with_suffix(".yaml").read_text(encoding="utf-8"))
        market["freight"] = shaped_freight(inp["market"], market.index)
    else:
        market, meta = pull_market(inp)
        market.reset_index().to_csv(OUT_DIR / f"{stem}_market.csv", index=False)
        (OUT_DIR / f"{stem}_market.yaml").write_text(yaml.safe_dump(meta, allow_unicode=True), encoding="utf-8")
    out = OUT_DIR / f"{stem}.xlsx"
    v = 1
    while out.exists():
        v += 1
        out = OUT_DIR / f"{stem}_v{v}.xlsx"

    base, worst, pr = inp["termsheet"]["base_port"], mt_inp["worst_port"], inp["pricing"]
    fuel = round(meta["fuel"], 2)
    probe = model(inp, mt_inp, market, fuel, {"hh_const": 0.0, "brent_slope": 0.0}, base, worst)
    probe.attrs["hh_slope"] = pr["hh_slope"]
    fb = flat(probe, "base")
    offers = {"hh_const": pr["hh_constant_offer"] if pr["hh_constant_offer"] is not None else math.ceil(fb["hh"] * 20) / 20,
              "brent_slope": pr["brent_slope_offer"] if pr["brent_slope_offer"] is not None
              else math.ceil(fb["brent"] * 1000) / 1000}
    py = model(inp, mt_inp, market, fuel, offers, base, worst)
    py.attrs["hh_slope"] = pr["hh_slope"]
    write_workbook(out, inp, mt_inp, market, meta, offers, valuation)
    print(f"\nWorkbook: {out}")
    if not a.no_excel:
        xl = excel_values(out, len(py))
        worst_diff = 0.0
        for key in ("fair_fob", "hh", "brent301", "base_fin_hh", "base_fin_brent", "base_im_hh", "base_im_brent",
                    "worst_im_brent", "base_be_price", "base_be_hh_const", "base_be_brent_slope",
                    "worst_be_price", "base_pnl_hh", "base_pnl_brent", "worst_pnl_hh", "worst_pnl_brent",
                    "fob_px", "base_fob_p_hh", "base_fob_hh_const", "base_fob_br_slope", "worst_fob_p_br",
                    "worst_fob_hh_const", "base_fob_pnl_hh", "base_fob_pnl_br", "worst_fob_pnl_hh", "worst_fob_pnl_br",
                    "fob_guar_cost", "nwe_ship", "base_fin_be", "base_ship", "worst_fin_be", "worst_ship",
                    "base_fob_fin", "base_fob_ship", "worst_fob_fin", "worst_fob_ship", "ins", "base_ins_px"):
            d = (xl[key].astype(float) - py[key]).abs().max()
            worst_diff = max(worst_diff, d)
            print(f"  Excel vs Python {key:20s} max |diff| = {d:.2e}")
        print("  CHECK", "OK" if worst_diff < 1e-6 else "FAILED")
    fw = flat(py, "worst")
    print(f"\nOffers in the workbook: HH {pr['hh_slope']:.0%} x HH + {offers['hh_const']:.2f} (2026 $); "
          f"Brent {offers['brent_slope']:.2%}")
    print(f"Flat BE  HH const base {fb['hh']:.3f} worst {fw['hh']:.3f} | Brent slope base {fb['brent']:.4%} worst {fw['brent']:.4%}")
    print(f"P&L at offers, base: HH {py.base_pnl_hh.sum():.2f} M$, Brent {py.base_pnl_brent.sum():.2f} M$")
    m = inp["fob_supply"]["target_margin_musd"]
    for t in ("base", "worst"):
        w = py[f"{t}_unload"]
        print(f"FOB Sabine supply, {t}, {m} M$/cargo: HH const "
              f"{((py[f'{t}_fob_p_hh'] - pr['hh_slope'] * py.hh) * w).sum() / (py.cpi * w).sum():.3f} at {pr['hh_slope']:.0%} HH | "
              f"Brent slope {(py[f'{t}_fob_p_br'] * w).sum() / (py.brent301 * w).sum():.4%} | avg FOB {py.fob_px.mean():.3f} | "
              f"finance {(py[f'{t}_fob_fin'] * w).sum() / w.sum():.3f} shipping {(py[f'{t}_fob_ship'] * w).sum() / w.sum():.3f} $/MMBtu")
    with pd.option_context("display.width", 220, "display.float_format", "{:.3f}".format):
        print(py.groupby("cy").apply(lambda g: pd.Series({
            "ttf": g.ttf_nwe.mean(), "hh": g.hh.mean(), "brent": g.brent301.mean(), "fob": g.fair_fob.mean(),
            "be_px": (g.base_be_price * g.base_unload).sum() / g.base_unload.sum(),
            "be_hh_c": ((g.base_be_price - pr["hh_slope"] * g.hh) * g.base_unload).sum() / (g.cpi * g.base_unload).sum(),
            "be_br_%": 100 * (g.base_be_price * g.base_unload).sum() / (g.brent301 * g.base_unload).sum(),
            "pnl_hh": g.base_pnl_hh.sum(), "pnl_br": g.base_pnl_brent.sum()}), include_groups=False).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
