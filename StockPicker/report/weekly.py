"""
============================================================
report/weekly.py  --  Weekly picks report (dark HTML)
============================================================
Renders the five picks with full attribution: why each name was
chosen, which factor families drove it, what changed since last
week, sector and risk exposure, and the model's own recent
track record.

Styling follows the BGN LNG desk convention (GitHub dark) so this
sits alongside the existing daily reports.
============================================================
"""

from __future__ import annotations

import datetime as dt
import html
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import REPORTS_DIR, SECTOR_COL
from ..features.registry import FEATURE_FAMILIES, family_of

BG = "#0D1117"
FG = "#C9D1D9"
BORDER = "#30363D"
PANEL = "#161B22"
GREEN = "#3FB950"
RED = "#F85149"
BLUE = "#58A6FF"
AMBER = "#D29922"


def _colour(v: float, invert: bool = False) -> str:
    if v is None or not np.isfinite(v):
        return FG
    good = (v < 0) if invert else (v > 0)
    return GREEN if good else RED


def _pct(v, dp: int = 2) -> str:
    return f"{v*100:.{dp}f}%" if v is not None and np.isfinite(v) else "&mdash;"


def _num(v, dp: int = 2) -> str:
    return f"{v:.{dp}f}" if v is not None and np.isfinite(v) else "&mdash;"


def family_scores(row: pd.Series) -> dict[str, float]:
    """Average standardised score per factor family for one name.

    This is the attribution the report is built around: it answers "was this
    picked for momentum, for revisions, or for being cheap" rather than
    presenting a single opaque number.
    """
    out = {}
    for fam, feats in FEATURE_FAMILIES.items():
        vals = [row.get(f"{f}_z") for f in feats if f"{f}_z" in row.index]
        vals = [v for v in vals if v is not None and np.isfinite(v)]
        if vals:
            out[fam] = float(np.mean(vals))
    return out


def _bar(value: float, lo: float = -2.0, hi: float = 2.0) -> str:
    """Small inline bar for a z-score, centred on zero."""
    if value is None or not np.isfinite(value):
        return ""
    v = max(lo, min(hi, value))
    pct = (v - lo) / (hi - lo) * 100
    mid = (0 - lo) / (hi - lo) * 100
    colour = GREEN if v >= 0 else RED
    left, width = (mid, pct - mid) if v >= 0 else (pct, mid - pct)
    return (
        f'<div style="position:relative;height:10px;background:{BG};'
        f'border:1px solid {BORDER};border-radius:2px;min-width:90px;">'
        f'<div style="position:absolute;left:{mid}%;top:0;width:1px;height:100%;background:{BORDER};"></div>'
        f'<div style="position:absolute;left:{left}%;width:{max(width,0.8)}%;height:100%;background:{colour};'
        f'opacity:0.85;"></div></div>'
    )


def _table(headers: list[str], rows: list[list[str]], aligns: list[str] | None = None) -> str:
    aligns = aligns or ["left"] * len(headers)
    th = "".join(
        f'<th style="text-align:{a};padding:7px 10px;border-bottom:2px solid {BORDER};'
        f'font-size:11px;text-transform:uppercase;letter-spacing:0.5px;color:#8B949E;">{h}</th>'
        for h, a in zip(headers, aligns)
    )
    trs = []
    for r in rows:
        tds = "".join(
            f'<td style="text-align:{a};padding:7px 10px;border-bottom:1px solid {BORDER};">{c}</td>'
            for c, a in zip(r, aligns)
        )
        trs.append(f"<tr>{tds}</tr>")
    return (
        f'<table style="width:100%;border-collapse:collapse;font-size:13px;">'
        f"<thead><tr>{th}</tr></thead><tbody>{''.join(trs)}</tbody></table>"
    )


def _span_label(perf: dict) -> str:
    """Elapsed calendar span, so a count of daily marks is not read as weeks."""
    start, end = perf.get("inception"), perf.get("asof")
    if start is None or end is None:
        return ""
    days = (pd.Timestamp(end) - pd.Timestamp(start)).days
    if days < 14:
        return f"over {days}d"
    if days < 120:
        return f"over {days/7:.0f}w"
    return f"over {days/30.44:.1f}m"


def _panel(title: str, body: str, subtitle: str = "") -> str:
    sub = (
        f'<div style="font-size:12px;color:#8B949E;margin-bottom:10px;">{subtitle}</div>'
        if subtitle else ""
    )
    return (
        f'<div style="background:{PANEL};border:1px solid {BORDER};border-radius:8px;'
        f'padding:16px;margin-bottom:16px;">'
        f'<div style="font-size:15px;font-weight:600;margin-bottom:4px;">{title}</div>'
        f"{sub}{body}</div>"
    )


def equity_curve_svg(hist: pd.DataFrame, width: int = 1100, height: int = 240) -> str:
    """Inline SVG of portfolio NAV against the benchmark.

    Drawn by hand rather than with a plotting library so the report stays a
    single self-contained file that opens anywhere, with no CDN dependency.
    """
    if hist is None or hist.empty or len(hist) < 2:
        return (f'<div style="color:#8B949E;font-size:13px;">'
                f'Equity curve appears once there are at least two weekly marks.</div>')

    d = hist.dropna(subset=["nav"]).sort_values("date")
    xs = pd.to_datetime(d["date"]).map(pd.Timestamp.toordinal).to_numpy(dtype=float)
    series = [("Portfolio", d["nav"].to_numpy(dtype=float), GREEN)]
    if "bench_nav" in d.columns and d["bench_nav"].notna().sum() >= 2:
        series.append(("Benchmark", d["bench_nav"].to_numpy(dtype=float), "#8B949E"))

    pad_l, pad_r, pad_t, pad_b = 62, 12, 12, 26
    all_y = np.concatenate([s[1][np.isfinite(s[1])] for s in series])
    y_lo, y_hi = float(np.nanmin(all_y)), float(np.nanmax(all_y))
    if y_hi <= y_lo:
        y_hi = y_lo * 1.01 + 1
    span = y_hi - y_lo
    y_lo -= span * 0.08
    y_hi += span * 0.08
    x_lo, x_hi = xs.min(), xs.max()

    def px(x):
        return pad_l + (x - x_lo) / max(x_hi - x_lo, 1e-9) * (width - pad_l - pad_r)

    def py(y):
        return pad_t + (y_hi - y) / max(y_hi - y_lo, 1e-9) * (height - pad_t - pad_b)

    parts = [f'<svg viewBox="0 0 {width} {height}" width="100%" '
             f'style="display:block;overflow:visible;" role="img" '
             f'aria-label="Portfolio net asset value against benchmark since inception">']

    # horizontal gridlines + y labels
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        yv = y_lo + frac * (y_hi - y_lo)
        y = py(yv)
        parts.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{width-pad_r}" y2="{y:.1f}" '
                     f'stroke="{BORDER}" stroke-width="1" opacity="0.5"/>')
        parts.append(f'<text x="{pad_l-8}" y="{y+4:.1f}" text-anchor="end" '
                     f'fill="#6E7681" font-size="11">{yv/1000:,.0f}k</text>')

    # starting-capital reference line
    if "starting_capital" in d.columns and d["starting_capital"].notna().any():
        cap = float(d["starting_capital"].dropna().iloc[0])
        if y_lo < cap < y_hi:
            y = py(cap)
            parts.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{width-pad_r}" y2="{y:.1f}" '
                         f'stroke="{AMBER}" stroke-width="1" stroke-dasharray="4 3" opacity="0.8"/>')

    for label, ys, colour in series:
        pts = " ".join(f"{px(x):.1f},{py(y):.1f}" for x, y in zip(xs, ys) if np.isfinite(y))
        if not pts:
            continue
        parts.append(f'<polyline points="{pts}" fill="none" stroke="{colour}" '
                     f'stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>')

    # date labels at each end
    parts.append(f'<text x="{pad_l}" y="{height-6}" fill="#6E7681" font-size="11">'
                 f'{pd.Timestamp(d["date"].iloc[0]):%d-%b-%y}</text>')
    parts.append(f'<text x="{width-pad_r}" y="{height-6}" text-anchor="end" '
                 f'fill="#6E7681" font-size="11">{pd.Timestamp(d["date"].iloc[-1]):%d-%b-%y}</text>')
    parts.append("</svg>")

    legend = " &nbsp; ".join(
        f'<span style="color:{c};">&#9644;</span> <span style="color:#8B949E;">{lab}</span>'
        for lab, _, c in series
    )
    return "".join(parts) + f'<div style="font-size:11px;margin-top:6px;">{legend}</div>'


def build_report(
    book: pd.DataFrame,
    asof: dt.date,
    previous_book: pd.DataFrame | None = None,
    performance: dict | None = None,
    track_record: pd.DataFrame | None = None,
    universe_size: int | None = None,
    notes: list[str] | None = None,
    portfolio: pd.DataFrame | None = None,
    nav_history: pd.DataFrame | None = None,
    live_perf: dict | None = None,
    orders: pd.DataFrame | None = None,
    rebalance_history: pd.DataFrame | None = None,
    weekly_holdings: pd.DataFrame | None = None,
    valued_at: dt.date | None = None,
) -> str:
    """Render the weekly report to an HTML string."""
    asof_s = pd.Timestamp(asof).strftime("%d-%b-%Y")
    valued_s = (
        f" &nbsp;&middot;&nbsp; valued {pd.Timestamp(valued_at):%d-%b-%Y}"
        if valued_at is not None and pd.Timestamp(valued_at) != pd.Timestamp(asof) else ""
    )

    # Describe the sizing rule actually in force rather than hard-coding one.
    tw_col = "target_weight" if "target_weight" in book.columns else "weight"
    weighting_label = "inverse-vol weighted"
    if tw_col in book.columns and len(book) > 1:
        spread = pd.to_numeric(book[tw_col], errors="coerce")
        if spread.notna().all() and (spread.max() - spread.min()) < 1e-6:
            weighting_label = "equally weighted"

    # The picks and factor-attribution panels require a *scored* book. The
    # daily revaluation job has only holdings -- rendering those panels from
    # positions would show a "picks" table with empty scores, which reads as
    # broken rather than as absent.
    has_scores = (
        book is not None and not book.empty
        and "score" in book.columns and book["score"].notna().any()
    )

    # ---------------- picks table ----------------------------------------
    prev_secs = set(previous_book["security"]) if previous_book is not None and not previous_book.empty else set()
    rows = []
    for _, r in book.iterrows():
        sec = r["security"]
        name = html.escape(str(r.get("NAME", sec)))
        ticker = sec.replace(" US Equity", "")
        is_new = sec not in prev_secs
        badge = (
            f'<span style="background:{BLUE};color:{BG};padding:1px 6px;border-radius:3px;'
            f'font-size:10px;font-weight:600;margin-left:6px;">NEW</span>' if is_new and prev_secs else ""
        )
        fam = family_scores(r)
        top = sorted(fam.items(), key=lambda kv: -abs(kv[1]))[:3]
        drivers = ", ".join(
            f'<span style="color:{GREEN if v>0 else RED};">{k} {v:+.2f}</span>' for k, v in top
        )
        rows.append([
            f'<b style="font-size:14px;">{ticker}</b>{badge}<br>'
            f'<span style="color:#8B949E;font-size:11px;">{name}</span>',
            html.escape(str(r.get(SECTOR_COL, "") or "—")),
            # target_weight when the caller sized the book itself (the live
            # ledger does), falling back to weight for backtest-shaped callers.
            f'<b>{_pct(r.get("target_weight", r.get("weight")), 1)}</b>',
            _num(r.get("score"), 3),
            _pct(r.get("vol_60"), 1),
            _num(r.get("beta"), 2),
            drivers,
        ])
    picks = _table(
        ["Name", "Sector", "Weight", "Score", "Vol 60d", "Beta", "Top factor drivers"],
        rows,
        ["left", "left", "right", "right", "right", "right", "left"],
    )

    # Characteristics of the selection itself, weighted by target allocation.
    # Only meaningful for a scored book; the daily job passes holdings only.
    if has_scores:
        tw = pd.to_numeric(
            book["target_weight"] if "target_weight" in book.columns else book.get("weight"),
            errors="coerce",
        ).fillna(0.0)
        denom = max(float(tw.sum()), 1e-9)
        picks += (
            f'<div style="font-size:12px;color:#8B949E;margin-top:10px;">'
            f'{len(book)} names from {universe_size or "&mdash;"} screened &nbsp;&middot;&nbsp; '
            f'weighted beta {_num(float((tw * pd.to_numeric(book.get("beta"), errors="coerce")).sum() / denom))}'
            f' &nbsp;&middot;&nbsp; weighted 60d vol '
            f'{_pct(float((tw * pd.to_numeric(book.get("vol_60"), errors="coerce")).sum() / denom), 1)}</div>'
        )

    # ---------------- changes vs last week --------------------------------
    changes_html = ""
    if previous_book is not None and not previous_book.empty:
        cur = set(book["security"])
        added = cur - prev_secs
        dropped = prev_secs - cur
        crows = []
        for s in sorted(added):
            r = book[book["security"] == s].iloc[0]
            crows.append([
                f'<span style="color:{GREEN};font-weight:600;">BUY</span>',
                s.replace(" US Equity", ""),
                html.escape(str(r.get("NAME", ""))),
                _pct(r.get("weight"), 1),
                _num(r.get("score"), 3),
            ])
        for s in sorted(dropped):
            r = previous_book[previous_book["security"] == s].iloc[0]
            realised = r.get("fwd_ret_1w")
            crows.append([
                f'<span style="color:{RED};font-weight:600;">SELL</span>',
                s.replace(" US Equity", ""),
                html.escape(str(r.get("NAME", ""))),
                _pct(r.get("weight"), 1),
                f'<span style="color:{_colour(realised)};">{_pct(realised)}</span>' if realised is not None else "&mdash;",
            ])
        if crows:
            changes_html = _panel(
                "Changes since last rebalance",
                _table(["Action", "Ticker", "Name", "Weight", "Score / realised"], crows,
                       ["left", "left", "left", "right", "right"]),
                f"{len(added)} in, {len(dropped)} out &mdash; turnover drives cost, so a quiet week is a good week.",
            )
        else:
            changes_html = _panel(
                "Changes since last rebalance",
                '<div style="color:#8B949E;">No changes &mdash; all five names retained.</div>',
            )

    # ---------------- factor attribution grid -----------------------------
    fam_rows = []
    all_fams = sorted({f for _, r in book.iterrows() for f in family_scores(r)})
    for _, r in book.iterrows():
        fam = family_scores(r)
        cells = [f'<b>{r["security"].replace(" US Equity","")}</b>']
        for f in all_fams:
            v = fam.get(f)
            cells.append(
                f'<div style="display:flex;align-items:center;gap:6px;">'
                f'<span style="color:{_colour(v)};min-width:38px;font-size:12px;">{_num(v)}</span>'
                f"{_bar(v)}</div>" if v is not None else "&mdash;"
            )
        fam_rows.append(cells)
    attribution = _panel(
        "Factor attribution",
        _table(["Ticker", *[f.title() for f in all_fams]], fam_rows,
               ["left"] + ["left"] * len(all_fams)),
        "Average standardised score per factor family. Positive = better than the sector-adjusted "
        "cross-section on that family. This is why each name is in the book.",
    )

    # ---------------- performance -----------------------------------------
    perf_html = ""
    if performance:
        p = performance
        prows = [
            ["CAGR (net)", f'<span style="color:{_colour(p.get("cagr"))};">{_pct(p.get("cagr"))}</span>'],
            ["Volatility", _pct(p.get("ann_vol"))],
            ["Sharpe", f'<b>{_num(p.get("sharpe"))}</b> <span style="color:#8B949E;">(t={_num(p.get("sharpe_t_stat"))})</span>'],
            ["Max drawdown", f'<span style="color:{RED};">{_pct(p.get("max_drawdown"))}</span>'],
            ["Benchmark CAGR", _pct(p.get("bench_cagr"))],
            ["Excess CAGR", f'<span style="color:{_colour(p.get("excess_cagr"))};">{_pct(p.get("excess_cagr"))}</span>'],
            ["Information ratio", _num(p.get("information_ratio"))],
            ["Alpha (ann)", f'{_pct(p.get("alpha_ann"))} <span style="color:#8B949E;">(t={_num(p.get("alpha_t_stat"))})</span>'],
            ["Up / down capture", f'{_num(p.get("up_capture"))} / {_num(p.get("down_capture"))}'],
        ]
        perf_html = _panel(
            "Backtested performance",
            _table(["Metric", "Value"], prows, ["left", "right"]),
            f'Walk-forward, survivorship-bias free, net of {p.get("cost_bps", 8)}bps round-trip costs. '
            "Past simulated performance is not a forecast.",
        )

    # ---------------- track record ----------------------------------------
    tr_html = ""
    if track_record is not None and not track_record.empty:
        trows = []
        for _, r in track_record.tail(12).iloc[::-1].iterrows():
            ex = r.get("excess")
            trows.append([
                pd.Timestamp(r["date"]).strftime("%d-%b-%y"),
                f'<span style="color:{_colour(r.get("strategy"))};">{_pct(r.get("strategy"))}</span>',
                _pct(r.get("benchmark")),
                f'<span style="color:{_colour(ex)};">{_pct(ex)}</span>',
                html.escape(str(r.get("names", ""))),
            ])
        tr_html = _panel(
            "Recent weekly track record",
            _table(["Week", "Strategy", "Benchmark", "Excess", "Holdings"], trows,
                   ["left", "right", "right", "right", "left"]),
            "Realised out-of-sample results, most recent first.",
        )

    # ---------------- live portfolio --------------------------------------
    live_html = ""
    if live_perf:
        p = live_perf
        tot, bench = p.get("total_return"), p.get("bench_return")
        headline = (
            f'<div style="display:flex;gap:28px;flex-wrap:wrap;align-items:baseline;margin-bottom:14px;">'
            f'<div><div style="font-size:11px;color:#8B949E;text-transform:uppercase;'
            f'letter-spacing:0.5px;">Net asset value</div>'
            f'<div style="font-size:30px;font-weight:600;">${p.get("nav", 0):,.0f}</div></div>'
            f'<div><div style="font-size:11px;color:#8B949E;text-transform:uppercase;'
            f'letter-spacing:0.5px;">P&amp;L</div>'
            f'<div style="font-size:24px;color:{_colour(p.get("pnl"))};">'
            f'{p.get("pnl", 0):+,.0f} <span style="font-size:15px;">({_pct(tot)})</span></div></div>'
            f'<div><div style="font-size:11px;color:#8B949E;text-transform:uppercase;'
            f'letter-spacing:0.5px;">vs benchmark</div>'
            f'<div style="font-size:24px;color:{_colour(p.get("excess_return"))};">'
            f'{_pct(p.get("excess_return"))}</div></div>'
            f'<div><div style="font-size:11px;color:#8B949E;text-transform:uppercase;'
            f'letter-spacing:0.5px;">Marks recorded</div>'
            f'<div style="font-size:24px;">{p.get("weeks", 0)}'
            f'<span style="font-size:13px;color:#8B949E;"> &nbsp;{_span_label(p)}</span>'
            f'</div></div>'
            f"</div>"
        )
        rows = [
            ["Starting capital", f'${p.get("starting_capital", 0):,.0f}'],
            ["Benchmark return", _pct(bench)],
            ["Trades to date", str(p.get("n_trades", 0))],
            ["Costs paid", f'${p.get("total_costs", 0):,.2f}'],
        ]
        if "sharpe" in p:
            rows += [
                ["CAGR (realised)", _pct(p.get("cagr"))],
                ["Volatility", _pct(p.get("ann_vol"))],
                ["Sharpe", _num(p.get("sharpe"))],
                ["Max drawdown", _pct(p.get("max_drawdown"))],
                ["Weekly hit rate", _pct(p.get("hit_rate"))],
            ]
        elif p.get("note"):
            rows.append(["Risk statistics", f'<span style="color:{AMBER};">{html.escape(p["note"])}</span>'])

        curve = equity_curve_svg(nav_history) if nav_history is not None else ""
        live_html = _panel(
            "Live paper portfolio",
            headline + curve + "<div style='margin-top:14px;'></div>"
            + _table(["Metric", "Value"], rows, ["left", "right"]),
            "Realised, out-of-sample. This is the only evidence that is not a backtest.",
        )

    # ---------------- holdings --------------------------------------------
    holdings_html = ""
    if portfolio is not None and not portfolio.empty:
        hrows = []
        for r in portfolio.sort_values("market_value", ascending=False).itertuples():
            upl = getattr(r, "unrealised_pct", None)
            hrows.append([
                f'<b>{r.security.replace(" US Equity", "")}</b><br>'
                f'<span style="color:#8B949E;font-size:11px;">{html.escape(str(r.name)[:34])}</span>',
                f"{r.shares:,.0f}",
                f"{getattr(r, 'avg_cost', float('nan')):,.2f}",
                f"{getattr(r, 'price', float('nan')):,.2f}",
                f"${r.market_value:,.0f}",
                _pct(getattr(r, "weight", None), 1),
                f'<span style="color:{_colour(upl)};">{_pct(upl)}</span>',
            ])
        holdings_html = _panel(
            "Current holdings",
            _table(["Name", "Shares", "Avg cost", "Last", "Value", "Weight", "Unrealised"],
                   hrows, ["left", "right", "right", "right", "right", "right", "right"]),
            f"Marked at {pd.Timestamp(valued_at or asof):%d-%b-%Y}.",
        )

    # ---------------- Monday order list -----------------------------------
    orders_html = ""
    if orders is not None:
        if orders.empty:
            orders_html = _panel(
                "Monday order list",
                f'<div style="color:{GREEN};font-size:14px;">No trades. '
                f'The book already matches this week&rsquo;s picks.</div>',
                "A quiet week is a good week -- turnover is the largest controllable cost.",
            )
        else:
            orows = []
            for o in orders.sort_values(["side", "security"]).itertuples():
                colour = GREEN if o.side == "BUY" else RED
                orows.append([
                    f'<span style="color:{colour};font-weight:600;">{o.side}</span>',
                    f'<b>{o.security.replace(" US Equity", "")}</b>',
                    html.escape(str(o.name)[:30]),
                    f"{o.shares:,.0f}",
                    f"{o.price:,.2f}",
                    f"${o.gross_value:,.0f}",
                    f'<span style="color:#8B949E;font-size:11px;">{o.reason}</span>',
                ])
            total = orders["gross_value"].sum()
            cost = orders["cost"].sum()
            orders_html = _panel(
                "Monday order list",
                _table(["Action", "Ticker", "Name", "Shares", "Ref price", "Value", "Why"],
                       orows, ["left", "left", "left", "right", "right", "right", "left"])
                + f'<div style="margin-top:10px;font-size:12px;color:#8B949E;">'
                  f'Traded value ${total:,.0f} &nbsp;&middot;&nbsp; estimated cost ${cost:,.2f}. '
                  f'Reference prices are Friday&rsquo;s close; work these at Monday&rsquo;s open.</div>',
                "EXIT / ENTRY are rank changes; TRIM / TOPUP are drift-band corrections.",
            )

    # ---------------- daily P&L ------------------------------------------
    daily_html = ""
    if nav_history is not None and not nav_history.empty and "change_usd" in nav_history.columns:
        d = nav_history.sort_values("date")
        recent = d.dropna(subset=["change_usd"]).tail(15).iloc[::-1]
        if not recent.empty:
            drows = []
            for r in recent.itertuples():
                mark = getattr(r, "kind", "daily")
                badge = (f'<span style="background:{BLUE};color:{BG};padding:1px 5px;'
                         f'border-radius:3px;font-size:9px;font-weight:600;margin-left:6px;">'
                         f'REBAL</span>') if mark == "rebalance" else ""
                drows.append([
                    f"{pd.Timestamp(r.date):%a %d-%b-%y}{badge}",
                    f"${r.nav:,.2f}",
                    f'<span style="color:{_colour(r.change_usd)};">{r.change_usd:+,.2f}</span>',
                    f'<span style="color:{_colour(r.change_usd)};">'
                    f'{_pct(getattr(r, "change_pct", None))}</span>',
                    _pct(getattr(r, "bench_change_pct", None)),
                    f'<span style="color:{_colour(getattr(r, "pnl_usd", None))};">'
                    f'{getattr(r, "pnl_usd", float("nan")):+,.2f}</span>',
                ])
            extremes = ""
            if live_perf and live_perf.get("best_day_usd") is not None:
                extremes = (
                    f'<div style="margin-top:10px;font-size:12px;color:#8B949E;">'
                    f'Best mark <span style="color:{GREEN};">'
                    f'{live_perf["best_day_usd"]:+,.2f}</span> &nbsp;&middot;&nbsp; '
                    f'worst <span style="color:{RED};">{live_perf["worst_day_usd"]:+,.2f}</span>'
                    f' &nbsp;&middot;&nbsp; {len(d)} marks recorded</div>'
                )
            daily_html = _panel(
                "Daily valuation history",
                _table(["Mark", "NAV", "Change ($)", "Change (%)", "Benchmark", "P&L to date"],
                       drows, ["left", "right", "right", "right", "right", "right"]) + extremes,
                "Most recent first. Holdings only change on the Friday marked REBAL; "
                "every other row is the same book re-priced.",
            )

    # ---------------- rebalance history -----------------------------------
    rebal_html = ""
    if rebalance_history is not None and not rebalance_history.empty:
        t = rebalance_history.sort_values("date", ascending=False)
        weeks = []
        for d8, g in t.groupby("date", sort=False):
            buys = g[g["side"] == "BUY"]
            sells = g[g["side"] == "SELL"]
            def _fmt(sub, colour):
                if sub.empty:
                    return '<span style="color:#6E7681;">&mdash;</span>'
                return ", ".join(
                    f'<span style="color:{colour};">{r.security.replace(" US Equity","")}'
                    f'<span style="color:#6E7681;font-size:10px;"> {r.reason.lower()}</span></span>'
                    for r in sub.itertuples()
                )
            weeks.append([
                f"{pd.Timestamp(d8):%d-%b-%y}",
                _fmt(buys, GREEN),
                _fmt(sells, RED),
                f'${g["gross_value"].sum():,.0f}',
                f'${g["cost"].sum():,.2f}',
            ])
        weeks = weeks[:20]
        rebal_html = _panel(
            "Rebalance history",
            _table(["Week", "Bought", "Sold", "Traded", "Cost"], weeks,
                   ["left", "left", "left", "right", "right"]),
            f"{len(t)} trades across {t['date'].nunique()} rebalances, "
            f"${t['cost'].sum():,.2f} in costs to date.",
        )

    # ---------------- holdings by week ------------------------------------
    weekly_html = ""
    if weekly_holdings is not None and not weekly_holdings.empty:
        wrows = []
        for r in weekly_holdings.sort_values("date", ascending=False).head(26).itertuples():
            wrows.append([
                f"{pd.Timestamp(r.date):%d-%b-%y}",
                f'<span style="font-family:ui-monospace,SFMono-Regular,Menlo,monospace;'
                f'font-size:12px;">{html.escape(str(r.names))}</span>',
                str(r.n),
                f"${r.nav:,.0f}" if pd.notna(r.nav) else "&mdash;",
            ])
        weekly_html = _panel(
            "Portfolio composition by week",
            _table(["Week of", "Holdings", "N", "NAV"], wrows,
                   ["left", "left", "right", "right"]),
            "What the book contained at each weekly rebalance.",
        )

    picks_panel = (
        _panel("Next week's picks", picks,
               "Ranked by walk-forward composite score, selected from the "
               "point-in-time index members.")
        if has_scores else ""
    )
    if not has_scores:
        attribution = ""

    notes_html = ""
    if notes:
        items = "".join(f"<li style='margin-bottom:5px;'>{html.escape(n)}</li>" for n in notes)
        notes_html = _panel("Notes and caveats", f"<ul style='margin:0;padding-left:18px;font-size:13px;color:#8B949E;'>{items}</ul>")

    return f"""<!DOCTYPE html>
<html><head><meta charset="utf-8">
<title>US Equity Weekly Picks &mdash; {asof_s}</title>
<style>
  body {{ background:{BG}; color:{FG}; font-family:-apple-system,Segoe UI,sans-serif;
          margin:0; padding:24px; max-width:1180px; margin-left:auto; margin-right:auto; }}
  h1 {{ font-size:22px; margin:0 0 4px 0; }}
  a {{ color:{BLUE}; }}
</style></head>
<body>
  <h1>US Equity &mdash; Weekly Picks</h1>
  <div style="color:#8B949E;font-size:13px;margin-bottom:20px;">
    Rebalance {asof_s}{valued_s} &nbsp;&middot;&nbsp; S&amp;P 500 universe &nbsp;&middot;&nbsp;
    long-only, {weighting_label} &nbsp;&middot;&nbsp; generated {dt.datetime.now():%d-%b-%Y %H:%M}
  </div>
  {live_html}
  {holdings_html}
  {daily_html}
  {orders_html}
  {picks_panel}
  {changes_html}
  {weekly_html}
  {rebal_html}
  {attribution}
  {perf_html}
  {tr_html}
  {notes_html}
  <div style="color:#6E7681;font-size:11px;margin-top:24px;border-top:1px solid {BORDER};padding-top:12px;">
    Generated by StockPicker. Research output, not investment advice. Bloomberg data.
  </div>
</body></html>"""


def save_report(html_str: str, asof: dt.date, directory: Path | None = None) -> Path:
    directory = directory or REPORTS_DIR
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"weekly_picks_{pd.Timestamp(asof):%Y-%m-%d}.html"
    path.write_text(html_str, encoding="utf-8")
    return path
