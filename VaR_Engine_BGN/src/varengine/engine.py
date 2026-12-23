"""One VaR run: book + cached market data -> P&L vectors -> risk numbers.

Full revaluation historical simulation. Every scenario reprices every trade on
today's levels moved by one historical day's factor shocks; nothing is
linearised except the delta-normal cross-check, which is reported beside the
historical number, never instead of it.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

from varengine import risk
from varengine.book import FX_FACTOR, Book, Cargo, load_book, lot_size, parse_factor
from varengine.config import ConfigError, get
from varengine.market import MarketData, apply_shocks
from varengine.pricing import cargo_prices, discount_factor, financing_book, leg_price, value_book


@dataclass
class Results:
    asof: pd.Timestamp
    placeholder: bool
    positions: pd.DataFrame
    levels: pd.DataFrame
    summary: dict
    by_group: pd.DataFrame
    component_es_group: pd.Series
    by_risk_class: pd.DataFrame
    component_es_trade: pd.Series
    deltas: pd.DataFrame
    delta_normal: dict
    backtest: dict
    backtest_detail: pd.DataFrame
    stressed: dict
    coverage: pd.DataFrame
    outliers: pd.DataFrame
    pnl_window: pd.DataFrame
    financing: pd.DataFrame
    financing_hedged: bool
    warnings: list[str] = field(default_factory=list)


CONTRACT_SIZES = "CONTRACT_SIZES"   # cache frame: Bloomberg contract size per lot-booked contract


def _check_lot_sizes(book: Book, market_cfg: dict, frames: dict, warnings: list[str]) -> None:
    """Lot conversions come from market.yaml; Bloomberg's contract size must agree."""
    lot_paper = [p for p in book.paper if p.booked_unit == "lots"]
    if not lot_paper:
        return
    sizes = frames.get(CONTRACT_SIZES)
    unchecked = []
    for p in lot_paper:
        ours = lot_size(p.hub, p.month, market_cfg)
        row = (sizes[(sizes["hub"] == p.hub) & (sizes["delivery_month"] == p.month.strftime("%Y-%m"))]
               if sizes is not None else pd.DataFrame())
        if row.empty:
            unchecked.append(p.id)
        elif not np.isclose(float(row["size"].iloc[0]), ours):
            raise ConfigError(f"paper {p.id}: one {p.hub} {p.month} lot is {ours:,.0f} by market.yaml but "
                              f"{float(row['size'].iloc[0]):,.0f} by Bloomberg ({row['ticker'].iloc[0]})")
    if unchecked:
        warnings.append(f"lot sizes of {', '.join(unchecked)} not checked against Bloomberg (no contract "
                        "sizes in this cache vintage - run refresh)")


def _as_arrays(levels: pd.Series) -> dict:
    return {f: np.array([v]) for f, v in levels.items()}


def _pnl(value_fn, levels: pd.Series, shocks: pd.DataFrame, shock_types: dict,
         base: pd.Series) -> pd.DataFrame:
    shocked = apply_shocks(levels, shocks, shock_types)
    values = value_fn(shocked)
    values.index = shocks.index
    return values - base


def _positions(book: Book, levels: pd.Series, base: pd.Series, base_fin: pd.Series,
               mmbtu_per_mwh: float) -> pd.DataFrame:
    lv = _as_arrays(levels)
    rows = []
    for t in book.trades:
        row = {"id": t.id, "group": t.group, "month": t.month.strftime("%Y-%m"), "mtm_usd": base[t.id]}
        if isinstance(t, Cargo):
            sale, cost = (float(x[0]) for x in cargo_prices(t, lv, mmbtu_per_mwh))
            row.update({"operation": t.operation, "volume": t.leg2.volume_mmbtu, "unit": "MMBtu",
                        "purchased_mmbtu": t.leg1.volume_mmbtu,
                        "side": f"buy {t.leg1.describe()}, sell {t.leg2.describe()}",
                        "leg1_price_usd_mmbtu": float(leg_price(t.leg1, t.month, lv, mmbtu_per_mwh)[0]),
                        "leg2_price_usd_mmbtu": float(leg_price(t.leg2, t.month, lv, mmbtu_per_mwh)[0]),
                        "sale_usd_mmbtu": sale, "cost_usd_mmbtu": cost, "margin_usd_mmbtu": sale - cost,
                        "commodity_mtm_usd": base[t.id] - base_fin[t.id], "financing_mtm_usd": base_fin[t.id]})
        else:
            row.update({"volume": t.volume, "unit": "MWh" if t.hub == "TTF" else "MMBtu",
                        "booked_volume": t.booked_volume, "booked_unit": t.booked_unit,
                        "side": "buy" if t.sign > 0 else "sell", "trade_price": t.price})
        rows.append(row)
    return pd.DataFrame(rows).set_index("id")


def _deltas(value_fn, levels: pd.Series, shock_types: dict, rel: float, abs_bump: float) -> pd.DataFrame:
    """dValue/dLevel per factor and trade, by central difference."""
    out = {}
    for f in levels.index:
        h = abs_bump if shock_types[f] == "abs" else abs(levels[f]) * rel
        up, dn = levels.copy(), levels.copy()
        up[f] += h
        dn[f] -= h
        out[f] = (value_fn(_as_arrays(up)).iloc[0] - value_fn(_as_arrays(dn)).iloc[0]) / (2.0 * h)
    return pd.DataFrame(out).T   # factor x trade


def _financing_table(book: Book, asof: pd.Timestamp, levels: pd.Series, base_fin: pd.Series,
                     fin_deltas: pd.DataFrame, fin_pnl: pd.DataFrame, fin_fn, rate_bump: float,
                     confs: list[float], method: str) -> pd.DataFrame:
    """Per cargo: payment dates, discount factors, financing MtM and the exposure it adds.

    Reported whether or not financing is hedged; ``in_var`` says whether it is
    in the P&L vectors.
    """
    bumped = fin_fn(_as_arrays(levels), replace(book.financing, rate=book.financing.rate + rate_bump)).iloc[0]
    curve_delta = fin_deltas.groupby(lambda f: parse_factor(f)[0]).sum()   # curve x cargo
    rows = []
    for c in book.cargoes:
        row = {"id": c.id, "status": c.status, "operation": c.operation, "delivery": c.delivery_date.date(),
               "purchase_paid": c.purchase_payment_date.date(), "sale_paid": c.sale_payment_date.date(),
               "days_financed": (c.sale_payment_date - c.purchase_payment_date).days,
               "df_purchase": discount_factor(asof, c.purchase_payment_date, book.financing),
               "df_sale": discount_factor(asof, c.sale_payment_date, book.financing),
               "financing_mtm_usd": base_fin[c.id]}
        row.update({f"delta_{curve}": d for curve, d in curve_delta[c.id].items()})
        # TTF futures (MWh) that flatten it: the delta is USD per EUR/MWh and one
        # MWh of future is worth EURUSD USD per EUR/MWh.
        row["ttf_hedge_mwh"] = -row.get("delta_TTF", 0.0) / levels[FX_FACTOR]
        row["rate_dv01_usd"] = bumped[c.id] - base_fin[c.id]
        x = fin_pnl[c.id].to_numpy()
        row.update({f"standalone_VaR{a:.0%}": risk.var(x, a, method) for a in confs})
        rows.append(row)
    return pd.DataFrame(rows).set_index("id")


def _coverage(used: pd.DataFrame, md: MarketData) -> pd.DataFrame:
    rows = {}
    for f in used.columns:
        k = md.target_tenor(f)
        u = used[f]
        rows[f] = {"target_tenor": k, "days": len(u), "exact": int((u == k).sum()),
                   "proxied": int((u.notna() & (u != k)).sum()), "missing_zeroed": int(u.isna().sum()),
                   "proxy_tenors": ",".join(str(int(x)) for x in sorted(u[u.notna() & (u != k)].unique()))}
    return pd.DataFrame(rows).T


def _longest_zero_run(x: np.ndarray) -> int:
    best = run = 0
    for v in x:
        run = run + 1 if v == 0.0 else 0
        best = max(best, run)
    return best


def run(asof: pd.Timestamp, market_cfg: dict, book_cfg: dict, frames: dict[str, pd.DataFrame]) -> Results:
    mmbtu_per_mwh = float(get(market_cfg, "units", "mmbtu_per_mwh"))
    vcfg = get(market_cfg, "var")
    ccfg = get(market_cfg, "checks")
    window = int(get(vcfg, "window_days"))
    confs = [float(a) for a in get(vcfg, "confidence_levels")]
    es_conf = float(get(vcfg, "es_confidence"))
    method = get(vcfg, "quantile_method")
    horizon = int(get(vcfg, "horizon_days"))
    warnings: list[str] = []

    book = load_book(book_cfg, market_cfg)
    if book.placeholder:
        warnings.append("PLACEHOLDER BOOK: config/book.yaml has placeholder: true - every number is "
                        "illustrative until the real deal terms are entered.")
    _check_lot_sizes(book, market_cfg, frames, warnings)
    factors = book.factors()
    md = MarketData(frames, market_cfg, asof)
    for name in sorted({parse_factor(f)[0] for f in factors}):
        if md.last_print[name] < md.asof:
            warnings.append(f"{name} levels carried forward from {md.last_print[name]:%Y-%m-%d} "
                            f"(no print on {md.asof:%Y-%m-%d} yet)")
    levels = md.levels(factors)
    shock_types = {f: md.shock_type(f) for f in factors}
    asof = md.asof
    hedged = book.financing.hedged
    # Hedged financing is valued on today's levels in every scenario: in MtM, out of P&L.
    fin_levels = _as_arrays(levels) if hedged else None

    def value_fn(lv: dict) -> pd.DataFrame:
        return value_book(book, lv, mmbtu_per_mwh, asof, fin_levels)

    def fin_fn(lv: dict, financing=None) -> pd.DataFrame:
        return financing_book(book, lv, mmbtu_per_mwh, asof, financing)

    base = value_fn(_as_arrays(levels)).iloc[0]
    base_fin = fin_fn(_as_arrays(levels)).iloc[0]

    shocks_all, used_all = md.shocks(factors)
    pnl_all = _pnl(value_fn, levels, shocks_all, shock_types, base)
    if len(pnl_all) < window:
        warnings.append(f"only {len(pnl_all)} scenario days available for a {window}-day window")
    pnl_win = pnl_all.iloc[-window:]
    shocks_win, used_win = shocks_all.iloc[-window:], used_all.iloc[-window:]
    total = pnl_win.sum(axis=1).to_numpy()

    summary = risk.summary(total, confs, es_conf, method, horizon)
    summary.update({"mtm_usd": float(base.sum()), "window_start": str(pnl_win.index[0].date()),
                    "window_end": str(pnl_win.index[-1].date())})

    # Payment-terms financing P&L per cargo: what it would be unhedged (always
    # reported), and what is in the book's P&L (zero when hedged).
    fin_pnl = _pnl(fin_fn, levels, shocks_win, shock_types, base_fin)
    fin_in_var = fin_pnl * 0.0 if hedged else fin_pnl

    # Groups split each cargo into its commodity margin and its financing.
    trade_group = {t.id: t.group for t in book.trades}
    commodity_pnl = pnl_win.copy()
    commodity_pnl[fin_in_var.columns] -= fin_in_var
    pnl_group = commodity_pnl.T.groupby(trade_group).sum().T
    if not hedged:
        pnl_group["payment_terms_financing"] = fin_in_var.sum(axis=1)
    by_group = risk.standalone_table(pnl_group, confs, es_conf, method)
    comp_group = risk.component_es(pnl_group, es_conf)
    comp_trade = risk.component_es(pnl_win, es_conf)

    # Risk-class VaR: shock one class of factors at a time, everything else held.
    classes = sorted({parse_factor(f)[0] for f in factors})
    pnl_class = {}
    for c in classes:
        masked = shocks_win.copy()
        masked.loc[:, [f for f in factors if parse_factor(f)[0] != c]] = 0.0
        pnl_class[c] = _pnl(value_fn, levels, masked, shock_types, base).sum(axis=1)
    pnl_class = pd.DataFrame(pnl_class)
    by_class = risk.standalone_table(pnl_class, confs, es_conf, method).rename(
        index={"TOTAL": "all classes (sum of class P&Ls)"})
    by_class.loc["cross-terms (full book - sum of classes)", f"VaR{confs[-1]:.0%}"] = (
        risk.var(total, confs[-1], method) - risk.var(pnl_class.sum(axis=1).to_numpy(), confs[-1], method))

    # Smoothed assessments: a share of unchanged days this high means 1-day VaR on
    # that curve understates, and sqrt-time scaling understates it further.
    zero_share_max = float(get(ccfg, "smoothed_zero_share_warn"))
    zero_share = (shocks_win == 0.0).mean().groupby(lambda f: parse_factor(f)[0]).mean()
    for c, share in zero_share[zero_share > zero_share_max].items():
        warnings.append(f"{c}: {share:.0%} of window days show no change (smoothed or stale assessment) - "
                        f"its 1-day VaR understates and the {horizon}-day sqrt scaling understates further")

    bump_rel, bump_abs = float(get(ccfg, "delta_bump_rel")), float(get(ccfg, "delta_bump_abs"))
    deltas = _deltas(value_fn, levels, shock_types, bump_rel, bump_abs)
    fin_deltas = _deltas(fin_fn, levels, shock_types, bump_rel, bump_abs)
    financing = _financing_table(book, asof, levels, base_fin, fin_deltas, fin_pnl, fin_fn,
                                 float(get(ccfg, "rate_bump")), confs, method)
    financing["in_var"] = not hedged

    # Delta-normal cross-check on the same window's absolute level changes.
    shocked_win = apply_shocks(levels, shocks_win, shock_types)
    changes = pd.DataFrame({f: shocked_win[f] - levels[f] for f in factors}, index=shocks_win.index)
    book_delta = deltas.sum(axis=1)
    delta_normal = {}
    gap_warn = float(get(ccfg, "delta_normal_gap_warn"))
    for a in confs:
        dn = risk.delta_normal_var(book_delta, changes, a)
        hist = summary[f"VaR{a:.0%}_1d"]
        ratio = hist / dn if dn > 0 else np.nan
        delta_normal[f"VaR{a:.0%}"] = {"historical": hist, "delta_normal": dn, "hist_over_dn": ratio}
        if np.isfinite(ratio) and abs(ratio - 1.0) > gap_warn:
            warnings.append(f"historical VaR{a:.0%} is {ratio:.2f}x delta-normal - fat tails, "
                            "nonlinearity or a data problem; check the worst scenario days")

    bcfg = get(vcfg, "backtest")
    bt, bt_detail = risk.backtest(pnl_all.sum(axis=1), int(get(bcfg, "window_days")),
                                  int(get(bcfg, "test_days")), float(get(bcfg, "confidence")), method,
                                  int(get(bcfg, "green_max")), int(get(bcfg, "yellow_max")))

    scfg = get(vcfg, "stressed_window")
    s_lo, s_hi = pd.Timestamp(get(scfg, "start")), pd.Timestamp(get(scfg, "end"))
    in_stress = (pnl_all.index >= s_lo) & (pnl_all.index <= s_hi)
    stressed = {"window": f"{s_lo.date()}..{s_hi.date()}", "n_scenarios": int(in_stress.sum())}
    if in_stress.sum() > 0:
        stress_total = pnl_all[in_stress].sum(axis=1).to_numpy()
        for a in confs:
            stressed[f"SVaR{a:.0%}_1d"] = risk.var(stress_total, a, method)
        stressed[f"SES{es_conf:.1%}_1d"] = risk.expected_shortfall(stress_total, es_conf)
        stress_cov = _coverage(used_all[in_stress], md)
        n_stress = int(in_stress.sum())
        share_by_curve = (stress_cov["missing_zeroed"].groupby(lambda f: parse_factor(f)[0]).max() / n_stress)
        share_by_curve = share_by_curve[share_by_curve > 0]
        if not share_by_curve.empty:
            stressed["coverage_warning"] = "zero shock (no history) on " + ", ".join(
                f"{c} {s:.1%} of days" for c, s in share_by_curve.sort_values(ascending=False).items())
            warnings.append("stressed VaR: " + stressed["coverage_warning"] +
                            " - that factor's stress risk is understated")

    coverage = _coverage(used_win, md)
    if (coverage["missing_zeroed"] > 0).any():
        warnings.append(f"{int((coverage['missing_zeroed'] > 0).sum())} factors have zero-filled scenario "
                        "days in the VaR window - see factor_coverage.csv")
    beyond = coverage[coverage["exact"] == 0]
    if not beyond.empty:
        warnings.append(f"{len(beyond)} factors never had their own tenor in the window and are "
                        f"fully proxied: {', '.join(beyond.index)}")

    thr = float(get(ccfg, "outlier_abs_return"))
    stale_n = int(get(ccfg, "stale_run_days"))
    out_rows = []
    for f in factors:
        s = shocks_win[f]
        for d, v in s[s.abs() > thr].items():
            out_rows.append({"factor": f, "date": d.date(), "shock": v, "issue": "outlier"})
        exact = s[used_win[f] == md.target_tenor(f)].to_numpy()
        run_len = _longest_zero_run(exact)
        if run_len >= stale_n:
            out_rows.append({"factor": f, "date": None, "shock": run_len, "issue": "stale_run_days"})
    outliers = pd.DataFrame(out_rows, columns=["factor", "date", "shock", "issue"])

    level_rows = []
    for f in factors:
        curve, month = parse_factor(f)
        unit = (get(market_cfg, "curves", curve, "unit") if month is not None
                else get(market_cfg, "scalars", curve, "unit"))
        level_rows.append({"factor": f, "level": levels[f], "unit": unit, "shock": shock_types[f],
                           "book_delta": book_delta[f]})
    level_table = pd.DataFrame(level_rows).set_index("factor")

    return Results(asof=md.asof, placeholder=book.placeholder,
                   positions=_positions(book, levels, base, base_fin, mmbtu_per_mwh), levels=level_table,
                   summary=summary, by_group=by_group, component_es_group=comp_group,
                   by_risk_class=by_class, component_es_trade=comp_trade, deltas=deltas,
                   delta_normal=delta_normal, backtest=bt, backtest_detail=bt_detail, stressed=stressed,
                   coverage=coverage, outliers=outliers, pnl_window=pnl_win, financing=financing,
                   financing_hedged=hedged, warnings=warnings)
