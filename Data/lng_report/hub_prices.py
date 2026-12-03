"""European hub spot (day-ahead) and M+1 prices, in $/MMBtu.

Builds the HTML block that sits next to the "European curves" chart in the
daily report: one table of spot and front-month (M+1) prices per hub, and one
of each hub's spread to TTF. Each hub, and each spread, has ONE source.

Source per hub (trader, 03-Dec-26: one source per hub, so the traders reading
the mail are not left reconciling sources):
  Bloomberg, live  TTF, NBP, THE -- the liquid hubs
  Platts close     PVB, TVB, PEG, PSV, ZTP, and the CEE hubs CEGH (Austrian
                   VTP), CZ VTP, SK VTP and MGP (Hungary), added 03-Dec-26

Bloomberg hubs, per leg, in order:
  1. bid/ask mid: both sides refreshed today and ask >= bid > 0
     (PEGAS DA screens; ICE Endex TTF, ICE NBP and EEX THE futures for M+1)
  2. a trade today (last differs from the settlement)
  3. a Bloomberg broker DA page quoted intraday (TTF, NBP back-up only; the
     06:00 overnight snapshot does not count)
  4. else the prior close (settlement / last print), still Bloomberg, shaded
Platts hubs: the latest Platts close (16:30 London, so the previous day in a
morning run). Should a flat price be missing, the flat is Platts TTF plus
Platts' hub-TTF differential. If Platts cannot be reached, the hub falls back
to Bloomberg's prior close where Bloomberg has one (not for TVB or the CEE
hubs, which then show N/A) and the table says so.

Spreads take the source of the hubs in them: between two Bloomberg hubs, mid
minus mid; otherwise Platts at one close (Platts' own hub-TTF differential
where it publishes one), so a spread never mixes today's screen with
yesterday's close.

Conversion: EUR/MWh x EURUSD / 3.412142; NBP GBp/therm x GBPUSD / 10, using
today's spot FX throughout, Platts values included.

Comparison 30-Nov..02-Dec-26 (same day, EUR/MWh): Platts and Bloomberg closes
within 0.1-0.9 flat and 0.2-0.3 on M+1 spreads to TTF; Bloomberg's MIBGAS LNG
index sat 2.6 below Platts TVB DA, so it is not used for TVB.
"""

from datetime import date, datetime, time as dt_time, timedelta

import pandas as pd
from xbbg import blp

from Data.lng_report.config import bbg_month_codes

MWH_PER_MMBTU = 3.412142  # EUR/MWh -> EUR/MMBtu divisor

# A broker page stamped at or before this time only carries the overnight
# snapshot, not an intraday quote.
_BROKER_SNAPSHOT = dt_time(6, 0)


def _eex(root):
    """EEX/PNX hub month future: one-digit year plus the M suffix (NCGF7M = Jan-27)."""
    return lambda m, y: f"{root}{m}{y % 10}M Comdty"


def _ice(root):
    """ICE future: two-digit year (TZTF27, FNF27)."""
    return lambda m, y: f"{root}{m}{y % 100:02d} Comdty"


# Per hub:
#   source        "bbg" or "platts" -- the one source the table shows
#   unit          the Bloomberg quote unit
#   bbg_spot/m1   (ticker or builder, role) tried in order; role "exch" or "broker".
#                 For Platts hubs these are only the fallback if Platts is down.
#   platts_spot/m1  (flat EUR/MWh symbol or None, hub-TTF diff symbol or None);
#                 descriptions and units: LNGDesk/database/platts_gas_symbols.csv
HUBS = {
    "PVB": dict(source="platts", unit="EUR/MWh", bbg_spot=[],
                bbg_m1=[(_eex("PXB"), "exch")],
                platts_spot=("GAPGA00", "GHPCG00"), platts_m1=("GAOCA00", "GHPCI00")),
    "TVB": dict(source="platts", unit="EUR/MWh", bbg_spot=[], bbg_m1=[],
                platts_spot=("TVBTD00", "GHPCZ00"), platts_m1=("TVBTM00", "TVBTDT0")),
    "PEG": dict(source="platts", unit="EUR/MWh", bbg_spot=[("PNXIGNDA Index", "exch")],
                bbg_m1=[(_eex("PNG"), "exch")],
                platts_spot=("GPGTD00", "GHPBN00"), platts_m1=("GPGTM00", "GHPBQ00")),
    "TTF": dict(source="bbg", unit="EUR/MWh",
                bbg_spot=[("EEDATTF1 Index", "exch"), ("TTFGDAHD Index", "broker")],
                bbg_m1=[(_ice("TZT"), "exch")],
                platts_spot=("GTFTX00", None), platts_m1=("GTFTM01", None)),
    "NBP": dict(source="bbg", unit="GBp/th",
                bbg_spot=[("PEGANBDA Index", "exch"), ("NBPGDAHD Index", "broker")],
                bbg_m1=[(_ice("FN"), "exch")],
                platts_spot=("AALJG00", "GHPAA00"), platts_m1=("AALJO00", "GHPAD00")),
    "PSV": dict(source="platts", unit="EUR/MWh", bbg_spot=[("PSVGDAHD Index", "broker")],
                bbg_m1=[(_eex("PSR"), "exch")],
                platts_spot=("GPVTD00", "GHPBW00"), platts_m1=("GPVTM00", "GHPBY00")),
    "ZTP": dict(source="platts", unit="EUR/MWh", bbg_spot=[("PNXIZTDA Index", "exch")],
                bbg_m1=[(_eex("ZTP"), "exch")],
                platts_spot=("ZTPTD00", "GHPAX00"), platts_m1=("ZTPTM00", "GHPAW00")),
    "THE": dict(source="bbg", unit="EUR/MWh", bbg_spot=[("EEDANCG1 Index", "exch")],
                bbg_m1=[(_eex("NCG"), "exch")],
                platts_spot=("GTHTD00", "GHPBD00"), platts_m1=("GTHTM00", "GHPBF00")),
    # Central/Eastern European hubs, Platts only (no Bloomberg fallback).
    "CEGH": dict(source="platts", unit="EUR/MWh", bbg_spot=[], bbg_m1=[],
                 platts_spot=("GABTD00", "GHPCD00"), platts_m1=("GABTM00", "GHPCF00")),
    "CZ VTP": dict(source="platts", unit="EUR/MWh", bbg_spot=[], bbg_m1=[],
                   platts_spot=("GCZDT00", "GHPCT00"), platts_m1=("GCZMT00", "GHPCV00")),
    "SK VTP": dict(source="platts", unit="EUR/MWh", bbg_spot=[], bbg_m1=[],
                   platts_spot=("GSKDT00", "GHPCW00"), platts_m1=("GSKMT00", "GHPCY00")),
    "MGP": dict(source="platts", unit="EUR/MWh", bbg_spot=[], bbg_m1=[],
                platts_spot=("GCAWT00", "GHPCQ00"), platts_m1=("GCEWT00", "GHPCS00")),
}

# Spreads shown in the second table, as (hub, reference).
SPREADS = [("PVB", "TTF"), ("TVB", "TTF"), ("PEG", "TTF"), ("NBP", "TTF"),
           ("PSV", "TTF"), ("ZTP", "TTF"), ("THE", "TTF"), ("CEGH", "TTF"),
           ("CZ VTP", "TTF"), ("SK VTP", "TTF"), ("MGP", "TTF"), ("PSV", "PVB")]

FX_TICKERS = {"EURUSD": "EUR Curncy", "GBPUSD": "GBP Curncy"}

_FIELDS = ["px_bid", "px_ask", "px_last", "px_settle", "last_update_dt",
           "last_update_bid_rt", "last_update_ask_rt"]

LEGS = ("spot", "m1")

# Colours: the report's dark theme, plus one tint per kind of price.
_BG, _FG, _BORDER, _ALT_ROW, _MUTED = "#0D1117", "#C9D1D9", "#30363D", "#161B22", "#8B949E"
_SOURCE_TINT = {
    "mid": "#1F3A5F",      # live two-sided bid/ask
    "last": "#1E3B2A",     # live trade / intraday broker quote
    "platts": "#3A3220",   # Platts close
    "prior": "#4A1F1F",    # Bloomberg prior close (no live price yet, or Platts down)
}
_SOURCE_LABEL = {"mid": "Bid/ask mid", "last": "Last trade", "platts": "Platts close",
                 "prior": "Prior close"}


def front_month(today):
    """(month code, year, label) of the M+1 contract as of `today`."""
    month = today.month % 12 + 1
    year = today.year + (1 if today.month == 12 else 0)
    return bbg_month_codes[month - 1], year, date(year, month, 1).strftime("%b-%y")


def _num(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return None if pd.isna(x) else x


def _stamp_time(stamp, today):
    """Bloomberg gives a time of day for an update made today, a date otherwise.

    Returns the time if the stamp is from today, else None.
    """
    if stamp is None or (not isinstance(stamp, (str, dt_time)) and pd.isna(stamp)):
        return None
    if isinstance(stamp, dt_time):
        return stamp
    if isinstance(stamp, str) and ":" in stamp:
        try:
            return dt_time.fromisoformat(stamp.strip())
        except ValueError:
            return dt_time(0, 0)
    try:
        return dt_time(0, 0) if pd.Timestamp(stamp).date() == today else None
    except (ValueError, TypeError):
        return None


def _is_today(stamp, today):
    return _stamp_time(stamp, today) is not None


def _live_sides(row, today, after=None):
    """Today's bid and ask (each None unless refreshed today, and after `after`
    if given); an inverted pair is dropped."""
    def side(px, stamp):
        t = _stamp_time(row.get(stamp), today)
        if t is None or (after is not None and t <= after):
            return None
        return _num(row.get(px))
    bid, ask = side("px_bid", "last_update_bid_rt"), side("px_ask", "last_update_ask_rt")
    if bid is not None and ask is not None and not ask >= bid > 0:
        return None, None
    return bid, ask


def _live_bbg(sources, raw, today):
    """The first live Bloomberg price for a leg: (bid, ask, mid, kind), or None."""
    for t, role in sources:
        if t not in raw.index:
            continue
        r = raw.loc[t]
        if role == "exch":
            if not _is_today(r.get("last_update_dt"), today):
                continue
            bid, ask = _live_sides(r, today)
            if bid is not None and ask is not None:
                return bid, ask, (bid + ask) / 2, "mid"
            last, settle = _num(r.get("px_last")), _num(r.get("px_settle"))
            # A future whose last still equals its settlement has not traded today.
            if last is not None and (settle is None or abs(last - settle) > 1e-9):
                return bid, ask, last, "last"
        else:  # broker page: live only if quoted intraday, after the overnight snapshot
            bid, ask = _live_sides(r, today, after=_BROKER_SNAPSHOT)
            if bid is None and ask is None:
                continue
            mid = (bid + ask) / 2 if bid is not None and ask is not None else _num(r.get("px_last"))
            if mid is not None:
                return bid, ask, mid, ("mid" if bid is not None and ask is not None else "last")
    return None


def _bbg_prior(sources, raw):
    """Bloomberg's prior close for a leg: (value, date) -- settlement, else last print."""
    for t, role in sources:
        if role != "exch" or t not in raw.index:
            continue
        r = raw.loc[t]
        v = _num(r.get("px_settle"))
        if v is None:
            v = _num(r.get("px_last"))
        if v is not None:
            d = r.get("last_update_dt")
            return v, (pd.Timestamp(d).date() if d is not None and pd.notna(d) else None)
    return None


# --- Platts ------------------------------------------------------------------

def _platts_symbols():
    syms = set()
    for spec in HUBS.values():
        for leg in LEGS:
            syms.update(s for s in spec[f"platts_{leg}"] if s)
    return sorted(syms)


def get_platts_closes(today, lookback_days=10):
    """Latest Platts close per symbol: {symbol: (value EUR/MWh, assess date)}.

    Uses the desk's Platts login (LNGDesk.platts_access.credentials).
    """
    import spgci as ci
    from LNGDesk.platts_access import credentials

    user, pw, appkey, _ = credentials()
    ci.set_credentials(user, pw, appkey)
    df = ci.MarketData().get_assessments_by_symbol_historical(
        symbol=_platts_symbols(), bate="c",
        assess_date_gte=today - timedelta(days=lookback_days), paginate=True)
    if df is None or df.empty:
        return {}
    df["d"] = pd.to_datetime(df["assessDate"]).dt.date
    df = df[df["d"] <= today].sort_values("d")
    last = df.groupby("symbol").tail(1)
    return {r.symbol: (float(r.value), r.d) for r in last.itertuples()}


def _platts_flat(hub, leg, closes):
    """(EUR/MWh, date) of a hub leg from Platts: the flat symbol, else TTF + diff."""
    flat, diff = HUBS[hub][f"platts_{leg}"]
    if flat and flat in closes:
        return closes[flat]
    ttf_flat = HUBS["TTF"][f"platts_{leg}"][0]
    if diff and diff in closes and ttf_flat in closes:
        (dv, dd), (tv, td) = closes[diff], closes[ttf_flat]
        if dd == td:
            return tv + dv, dd
    return None


def _platts_spread(hub, ref, leg, closes):
    """(EUR/MWh, date) of hub minus ref from Platts at one close, or None."""
    if ref == "TTF":
        diff = HUBS[hub][f"platts_{leg}"][1]
        if diff and diff in closes:
            return closes[diff]
    a, b = _platts_flat(hub, leg, closes), _platts_flat(ref, leg, closes)
    if a and b and a[1] == b[1]:
        return a[0] - b[0], a[1]
    return None


# --- Assembly ----------------------------------------------------------------

def _source_label(dates, platts):
    """One label for a hub or spread: 'Bloomberg', or 'Platts dd-Mon'."""
    if not platts:
        return "Bloomberg"
    dates = sorted({d for d in dates if d})
    return "Platts " + "/".join(f"{d:%d-%b}" for d in dates) if dates else "Platts"


def get_hub_prices(today=None):
    """Spot and M+1 per hub in $/MMBtu, each hub from its one source.

    Returns (table, meta): `table` is indexed by hub with columns source plus,
    per leg ("spot", "m1"), <leg>_bid/_ask/_mid/_kind/_asof; `meta` holds the
    M+1 label, FX, the Platts closes and the pull time.
    """
    today = today or datetime.now().date()
    m_code, m_year, m_label = front_month(today)

    bbg_legs = {}
    for hub, spec in HUBS.items():
        bbg_legs[(hub, "spot")] = spec["bbg_spot"]
        bbg_legs[(hub, "m1")] = [(t(m_code, m_year) if callable(t) else t, role)
                                 for t, role in spec["bbg_m1"]]
    tickers = sorted({t for srcs in bbg_legs.values() for t, _ in srcs} | set(FX_TICKERS.values()))

    raw = blp.bdp(tickers, _FIELDS)
    raw.columns = [c.lower() for c in raw.columns]

    fx = {k: _num(raw.loc[t, "px_last"]) if t in raw.index else None for k, t in FX_TICKERS.items()}
    if not fx["EURUSD"] or not fx["GBPUSD"]:
        raise RuntimeError(f"Bloomberg returned no FX for the hub table: {fx}")
    factor = {"EUR/MWh": fx["EURUSD"] / MWH_PER_MMBTU, "GBp/th": fx["GBPUSD"] / 10}
    eur = factor["EUR/MWh"]

    try:
        closes, platts_error = get_platts_closes(today), None
    except Exception as exc:  # the table still goes out, Platts hubs on Bloomberg's prior close
        print(f"Platts closes unavailable for the hub table: {exc!r}")
        closes, platts_error = {}, type(exc).__name__

    rows = {}
    for hub, spec in HUBS.items():
        k = factor[spec["unit"]]
        out, platts_used = {}, True
        for leg in LEGS:
            rec = None
            if spec["source"] == "bbg":
                live = _live_bbg(bbg_legs[(hub, leg)], raw, today)
                if live:
                    bid, ask, mid, kind = live
                    rec = dict(bid=None if bid is None else bid * k, ask=None if ask is None else ask * k,
                               mid=mid * k, kind=kind, asof=today)
            else:
                p = _platts_flat(hub, leg, closes)
                if p is not None:
                    rec = dict(bid=None, ask=None, mid=p[0] * eur, kind="platts", asof=p[1])
            if rec is None:  # no live Bloomberg price yet, or Platts down
                prior = _bbg_prior(bbg_legs[(hub, leg)], raw)
                rec = dict(bid=None, ask=None, mid=None if prior is None else prior[0] * k,
                           kind=None if prior is None else "prior",
                           asof=None if prior is None else prior[1])
            platts_used &= rec["kind"] == "platts"
            out.update({f"{leg}_{f}": v for f, v in rec.items()})
        # A Platts hub whose Platts data failed is labelled by what it actually shows.
        label = _source_label([out["spot_asof"], out["m1_asof"]], platts_used)
        out["source"] = label + (" (prior close)" if spec["source"] == "platts" and not platts_used else "")
        if out["spot_mid"] is None and out["m1_mid"] is None:  # nothing to show (Platts-only hub, Platts down)
            out["source"] = "n/a"
        rows[hub] = out

    table = pd.DataFrame.from_dict(rows, orient="index")
    meta = {"m1_label": m_label, "fx": fx, "today": today, "closes": closes,
            "platts_error": platts_error, "pulled_at": datetime.now().strftime("%H:%M")}
    return table, meta


def hub_spreads(table, meta):
    """Hub minus reference per leg, with one source per spread.

    Between two Bloomberg hubs: mid minus mid. Otherwise both legs from one
    Platts close; if Platts is unavailable, the two mids as shown, labelled.
    """
    eur = meta["fx"]["EURUSD"] / MWH_PER_MMBTU
    vals, labels = {}, {}
    for hub, ref in SPREADS:
        name = f"{hub}-{ref}"
        both_bbg = HUBS[hub]["source"] == "bbg" and HUBS[ref]["source"] == "bbg"
        row, dates, platts_ok = {}, [], True
        for leg in LEGS:
            h, r = table.loc[hub, f"{leg}_mid"], table.loc[ref, f"{leg}_mid"]
            p = None if both_bbg else _platts_spread(hub, ref, leg, meta["closes"])
            if p is not None:
                row[leg] = p[0] * eur
                dates.append(p[1])
            else:
                platts_ok &= both_bbg
                row[leg] = h - r if pd.notna(h) and pd.notna(r) else None
        vals[name] = row
        labels[name] = (_source_label(dates, not both_bbg) if platts_ok
                        else "n/a" if all(row[leg] is None for leg in LEGS)
                        else "Mixed (Platts down)")
    return pd.DataFrame.from_dict(vals, orient="index"), pd.Series(labels)


# --- HTML --------------------------------------------------------------------

def _fmt(v, blank="N/A"):
    return blank if v is None or pd.isna(v) else f"{v:,.2f}"


def _td(text, bg=None, bold=False, align="right", color=None, size=11):
    style = (f"border:1px solid {_BORDER}; padding:2px 4px; text-align:{align}; "
             f"white-space:nowrap; font-size:{size}px; line-height:14px;")
    if bg:
        style += f" background-color:{bg};"
    if bold:
        style += " font-weight:bold;"
    if color:
        style += f" color:{color};"
    return f'<td style="{style}">{text}</td>'


def _th(text, align="center", colspan=1, rowspan=1):
    return (f'<th colspan="{colspan}" rowspan="{rowspan}" style="border:1px solid {_BORDER}; '
            f'padding:2px 4px; text-align:{align}; white-space:nowrap; font-size:11px; '
            f'line-height:14px; background-color:{_ALT_ROW};">{text}</th>')


def _spread_color(v):
    if v is None or pd.isna(v):
        return _MUTED
    return "#3FB950" if v > 0 else ("#F85149" if v < 0 else _FG)


def render_hub_table_html(table, meta):
    """The two tables as one inline-styled HTML block that survives Outlook."""
    m1 = meta["m1_label"]
    price_rows = []
    for i, hub in enumerate(table.index):
        r = table.loc[hub]
        bg = _ALT_ROW if i % 2 else _BG
        cells = [_td(hub, bold=True, align="left"),
                 _td(r["source"], align="left", color=_MUTED, size=10)]
        for leg in LEGS:
            # Platts publishes closes only: a dash, not "N/A", for its bid/ask.
            cells += [_td(_fmt(r[f"{leg}_bid"], blank="&ndash;"), color=_MUTED),
                      _td(_fmt(r[f"{leg}_ask"], blank="&ndash;"), color=_MUTED),
                      _td(_fmt(r[f"{leg}_mid"]), bold=True, bg=_SOURCE_TINT.get(r[f"{leg}_kind"]))]
        price_rows.append(f'<tr style="background-color:{bg};">{"".join(cells)}</tr>')

    spreads, labels = hub_spreads(table, meta)
    spread_rows = []
    for i, name in enumerate(spreads.index):
        bg = _ALT_ROW if i % 2 else _BG
        s = spreads.loc[name]
        spread_rows.append(
            f'<tr style="background-color:{bg};">{_td(name, bold=True, align="left")}'
            f'{_td(labels[name], align="left", color=_MUTED, size=10)}'
            f'{_td(_fmt(s["spot"]), color=_spread_color(s["spot"]))}'
            f'{_td(_fmt(s["m1"]), color=_spread_color(s["m1"]))}</tr>')

    used = {table.loc[h, f"{leg}_kind"] for h in table.index for leg in LEGS}
    legend = " &nbsp; ".join(
        f'<span style="background-color:{_SOURCE_TINT[k]}; border:1px solid {_BORDER}; '
        f'padding:0 5px;">&nbsp;</span> {_SOURCE_LABEL[k]}' for k in _SOURCE_TINT if k in used)

    fx = meta["fx"]
    p_dates = sorted({table.loc[h, f"{leg}_asof"] for h in table.index for leg in LEGS
                      if table.loc[h, f"{leg}_kind"] == "platts"})
    platts_asof = ("Platts close " + "/".join(f"{d:%d-%b}" for d in p_dates)) if p_dates else "Platts n/a"
    warn = (f'<br><span style="color:#F0883E;">Platts unavailable ({meta["platts_error"]}): '
            f'Platts hubs show Bloomberg prior closes where Bloomberg has one.</span>'
            if meta.get("platts_error") else "")

    tbl = ('<table cellpadding="0" cellspacing="0" border="0" '
           f'style="border-collapse:collapse; color:{_FG}; font-family:Arial, sans-serif; '
           'margin:0 0 4px 0;">')
    return f"""<div style="background-color:{_BG}; color:{_FG}; font-family:Arial, sans-serif;
            font-size:11px; line-height:14px; padding:5px 5px 3px 5px;">
    <div style="font-size:13px; font-weight:bold; margin:0 0 5px 2px;">
        European hubs: spot (DA) and M+1 ({m1}), $/MMBtu
        <span style="color:{_MUTED}; font-weight:normal; font-size:11px;">
            &middot; Bloomberg live {meta['pulled_at']} &middot; {platts_asof}</span>
    </div>
    <table cellpadding="0" cellspacing="0" border="0" style="border-collapse:collapse; margin:0 auto;">
    <tr><td style="vertical-align:top; padding:0 6px 0 0;">
    {tbl}
        <tr>{_th("Hub", align="left", rowspan=2)}{_th("Source", align="left", rowspan=2)}{_th("Spot (DA)", colspan=3)}{_th(f"M+1 {m1}", colspan=3)}</tr>
        <tr>{_th("Bid")}{_th("Ask")}{_th("Mid")}{_th("Bid")}{_th("Ask")}{_th("Mid")}</tr>
        {"".join(price_rows)}
    </table>
    </td><td style="vertical-align:top; padding:0;">
    {tbl}
        <tr>{_th("Spread", align="left", rowspan=2)}{_th("Source", align="left", rowspan=2)}{_th("$/MMBtu", colspan=2)}</tr>
        <tr>{_th("Spot")}{_th("M+1")}</tr>
        {"".join(spread_rows)}
    </table>
    </td></tr></table>
    <div style="font-size:10px; color:{_MUTED}; line-height:13px; margin:2px;">
        {legend}<br>
        Bloomberg: PEGAS DA; ICE Endex TTF, ICE NBP, EEX THE M+1. Platts: 16:30 London close.
        Spreads use one source: Bloomberg mid minus mid between TTF/NBP/THE, Platts close for all others.
        FX spot: EURUSD {fx['EURUSD']:.4f}, GBPUSD {fx['GBPUSD']:.4f}.{warn}
    </div>
</div>"""


def build_hub_table_html(today=None):
    """Pull the prices and render the block; a short notice if Bloomberg fails.

    The daily report must still go out when this block cannot be built.
    """
    try:
        table, meta = get_hub_prices(today)
        return render_hub_table_html(table, meta)
    except Exception as exc:
        print(f"Hub price table skipped: {exc!r}")
        return (f'<div style="background-color:{_BG}; color:{_MUTED}; font-family:Arial, sans-serif; '
                f'font-size:12px; padding:8px;">European hub price table unavailable: '
                f'{type(exc).__name__}</div>')


if __name__ == "__main__":
    import os

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    t, m = get_hub_prices()
    print({k: v for k, v in m.items() if k != "closes"})
    print(t.round(3).to_string())
    sv, sl = hub_spreads(t, m)
    print(sv.round(3).assign(source=sl).to_string())
    out = r"C:\Marti\BGN_LNG\output\hub_prices_preview.html"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write(f"<html><body style='background:{_BG}; width:600px'>{render_hub_table_html(t, m)}</body></html>")
    print("Preview:", out)
