"""Write a run to ``output/<asof>/``: summary.md for people, CSVs for checking."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from varengine.engine import Results


def _usd(x: float) -> str:
    return f"{x:,.0f}"


def _md_table(frame: pd.DataFrame, money: bool = True) -> str:
    shown = frame.copy()
    if money:
        shown = shown.apply(lambda col: col.map(lambda v: _usd(v) if isinstance(v, (int, float)) and pd.notna(v)
                                                 else ("" if pd.isna(v) else v)))
    header = "| | " + " | ".join(str(c) for c in shown.columns) + " |"
    sep = "|---|" + "---:|" * len(shown.columns)
    body = ["| " + str(i) + " | " + " | ".join(str(v) for v in row) + " |" for i, row in shown.iterrows()]
    return "\n".join([header, sep, *body])


def _positions_table(pos: pd.DataFrame) -> pd.DataFrame:
    """Cargoes by operation; paper as booked (e.g. 5 lots) and in the hub's unit."""
    booked = pos.get("booked_volume", pd.Series(index=pos.index, dtype=float))
    booked_unit = pos.get("booked_unit", pd.Series(index=pos.index, dtype=object))
    as_booked = [f"{_usd(b)} {u}" if pd.notna(b) else f"{_usd(v)} {unit}"
                 for b, u, v, unit in zip(booked, booked_unit, pos["volume"], pos["unit"])]
    return pd.DataFrame({
        "group": pos["group"],
        "operation": pos.get("operation", pd.Series(index=pos.index, dtype=object)).fillna(""),
        "month": pos["month"],
        "side": pos["side"],
        "volume as booked": as_booked,
        "volume (quote unit)": [f"{_usd(v)} {u}" for v, u in zip(pos["volume"], pos["unit"])],
        "MtM": pos["mtm_usd"].map(_usd),
    }, index=pos.index)


def write(res: Results, out_root: Path, run_meta: dict) -> Path:
    folder = Path(out_root) / res.asof.strftime("%Y-%m-%d")
    folder.mkdir(parents=True, exist_ok=True)

    res.positions.to_csv(folder / "positions.csv")
    res.levels.to_csv(folder / "levels_and_deltas.csv")
    res.deltas.to_csv(folder / "deltas.csv")
    res.by_group.to_csv(folder / "var_by_group.csv")
    res.by_risk_class.to_csv(folder / "var_by_risk_class.csv")
    res.component_es_trade.to_csv(folder / "component_es_by_trade.csv", header=["component_es_usd"])
    res.coverage.to_csv(folder / "factor_coverage.csv")
    res.outliers.to_csv(folder / "data_flags.csv", index=False)
    res.pnl_window.to_csv(folder / "pnl_vectors.csv")
    res.backtest_detail.to_csv(folder / "backtest.csv")
    res.financing.to_csv(folder / "payment_terms_financing.csv")

    s = res.summary
    lines = [f"# VaR report - as of {res.asof:%Y-%m-%d}", ""]
    if res.placeholder:
        lines += ["> **PLACEHOLDER BOOK - numbers are illustrative.** `config/book.yaml` still carries "
                  "`placeholder: true`.", ""]
    lines += [f"Run {run_meta.get('run_at', '')} - config hash `{run_meta.get('config_hash', '')}` - "
              f"market data vintage `{run_meta.get('vintage', '')}`", "",
              "## Headline (USD, positive = loss)", "",
              f"- Book MtM (margin still to earn, physical legs discounted from their payment dates): "
              f"**{_usd(s['mtm_usd'])}**",
              f"- Window: {s['window_start']} .. {s['window_end']} ({s['n_scenarios']} scenarios, "
              "1-day historical simulation, full revaluation)"]
    for k, v in s.items():
        if k.startswith(("VaR", "ES")):
            lines.append(f"- {k}: **{_usd(v)}**")
    lines.append(f"- Worst scenario day: {_usd(s['worst_day'])}")
    st = res.stressed
    lines += ["", f"Stressed window {st['window']} ({st['n_scenarios']} scenarios): " +
              ", ".join(f"{k} {_usd(v)}" for k, v in st.items() if k.startswith(("SVaR", "SES")))]

    lines += ["", "## Warnings", ""]
    lines += [f"- {w}" for w in res.warnings] or ["- none"]

    lines += ["", "## VaR by book (standalone, 1-day)", "", _md_table(res.by_group), "",
              "Component ES (adds to total ES):", "",
              _md_table(res.component_es_group.to_frame("component ES")), "",
              "## VaR by risk class (only that class shocked, 1-day)", "", _md_table(res.by_risk_class), ""]

    lv = res.levels.assign(curve=res.levels.index.str.split("|").str[0])
    exposure = lv.groupby("curve").agg(unit=("unit", "first"), book_delta=("book_delta", "sum"))
    exposure["book_delta"] = exposure["book_delta"].map(_usd)
    lines += ["## Exposures", "",
              "Book delta summed over delivery months: USD P&L per +1 unit of the quote.", "",
              _md_table(exposure, money=False), "",
              "Per factor: `levels_and_deltas.csv`; per trade and factor: `deltas.csv`.", ""]

    fin = res.financing
    state = ("HEDGED - shown for information, not in VaR" if res.financing_hedged
             else "UNHEDGED - included in every number above")
    shown = pd.DataFrame({
        "status": fin["status"],
        "operation": fin["operation"],
        "delivery": fin["delivery"].astype(str),
        "we pay": fin["purchase_paid"].astype(str),
        "Egypt pays": fin["sale_paid"].astype(str),
        "financing MtM": fin["financing_mtm_usd"].map(_usd),
        "TTF delta (USD per EUR/MWh)": fin.get("delta_TTF", pd.Series(0.0, index=fin.index)).map(_usd),
        "TTF hedge (MWh to buy)": fin["ttf_hedge_mwh"].map(_usd),
        "EURUSD delta (USD per +1)": fin.get("delta_EURUSD", pd.Series(0.0, index=fin.index)).map(_usd),
        "rate DV01": fin["rate_dv01_usd"].map(_usd),
        **{c.replace("standalone_", "standalone "): fin[c].map(_usd)
           for c in fin.columns if c.startswith("standalone_")},
    })
    shown.loc["TOTAL"] = ["", "", "", "", "",
                          _usd(fin["financing_mtm_usd"].sum()),
                          _usd(fin.get("delta_TTF", pd.Series(0.0)).sum()),
                          _usd(fin["ttf_hedge_mwh"].sum()),
                          _usd(fin.get("delta_EURUSD", pd.Series(0.0)).sum()), _usd(fin["rate_dv01_usd"].sum()),
                          *["" for c in fin.columns if c.startswith("standalone_")]]
    lines += ["## Payment-terms financing exposure, per cargo", "",
              f"Financing is **{state}**. We pay our seller soon after delivery and Egypt pays months "
              "later, so each cargo's invoice is financed in between. The cost of that scales with the "
              "price, so it is a short flat-price position on top of the commodity margin. TTF hedge = "
              "TTF futures to buy to flatten it. Rate DV01 = MtM change for +1bp on the cost of funds "
              "(not a VaR factor). The TTF invoice is converted at EURUSD, so financing is also short EUR: TTF futures hedge the TTF part only. Other curve deltas are in "
              "`payment_terms_financing.csv`.", "",
              _md_table(shown, money=False), ""]

    dn = pd.DataFrame(res.delta_normal).T
    dn["historical"] = dn["historical"].map(_usd)
    dn["delta_normal"] = dn["delta_normal"].map(_usd)
    dn["hist_over_dn"] = dn["hist_over_dn"].map(lambda v: f"{v:.2f}")
    lines += ["## Cross-check: historical vs delta-normal (1-day)", "", _md_table(dn, money=False), ""]

    bt = res.backtest
    lines += ["## Backtest (hypothetical P&L of today's static book)", ""]
    if "exceptions" in bt:
        lines += [f"- {bt['days']} days, {bt['exceptions']} exceptions vs {bt['expected']:.1f} expected; "
                  f"Kupiec p = {bt['kupiec_p']:.3f}; Basel zone **{bt['zone']}**"]
    else:
        lines += [f"- {bt['status']}"]

    cov = res.coverage
    lines += ["", "## Data coverage in the VaR window", "",
              f"- {len(cov)} factors; {int((cov['proxied'] > 0).sum())} use a neighbouring tenor on some days; "
              f"{int((cov['missing_zeroed'] > 0).sum())} have zero-filled days. Detail: `factor_coverage.csv`.",
              f"- Data flags (outliers / stale runs, flagged not removed): {len(res.outliers)} - "
              "`data_flags.csv`.", "",
              "## Positions", "", _md_table(_positions_table(res.positions), money=False), ""]
    (folder / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    return folder
