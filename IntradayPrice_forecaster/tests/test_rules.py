"""Causality of the technical rules and regimes (D-019): no event, regime or fill uses later data."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ipf import config, instruments as I, rules as R

RAW = Path(config.data_cfg()["raw_dir"])
pytestmark = pytest.mark.skipif(not (RAW / "TTF_intraday_data.csv").exists(), reason="no raw data")


@pytest.fixture(scope="module")
def P30():
    from ipf.search import panel
    return panel("p30")


@pytest.mark.parametrize("name", ["TTF_M1", "HH_M1M2", "TTF_Brent_M1"])
def test_events_do_not_look_ahead(P30, name):
    ins = I.get(name)
    ob = R.observations(P30, ins)
    cut = len(ob) // 2
    for rule, grid in R.GRID.items():
        if rule == "vwap" and ins.kind != "outright":
            continue
        for prm in grid:
            full = R.events(P30, ins, ob, rule, prm)
            short = R.events(P30, ins, ob.iloc[:cut].copy(), rule, prm)
            assert np.array_equal(full[:cut], short), (rule, prm)


def test_regimes_do_not_look_ahead(P30):
    d = R.daily_stats(P30, I.get("Brent_M1"))
    full = R.regimes(d)
    k = len(d) * 2 // 3
    part = R.regimes(d.iloc[:k])
    for col in ("vol_regime", "trend_regime"):
        assert full[col].iloc[:k].fillna("na").equals(part[col].fillna("na")), col
    # the label of day D does not depend on day D itself
    d2 = d.copy()
    d2.iloc[k, :] = d2.iloc[k, :] * 50
    assert R.regimes(d2)["vol_regime"].iloc[:k + 1].fillna("na").equals(full["vol_regime"].iloc[:k + 1].fillna("na"))


def test_trades_fill_after_signal_and_stay_intraday(P30):
    ins = I.get("TTF_M1")
    ob = R.observations(P30, ins)
    lc, cost = R.session_last_core(P30, ins), R.cost_per_trade(P30, ins)
    ev = R.events(P30, ins, ob, "macd", (12, 26, 9))
    sig_rows = set(ob.row.to_numpy()[ev != 0])
    td = P30.comms["TTF"].trade_date
    for ex in R.EXITS:
        t = R.simulate(P30, ins, ob, ev, ex, lc, cost)
        assert len(t) > 50
        f, x = t.fill.to_numpy().astype(int), t.exit.to_numpy().astype(int)
        assert (x > f).all()
        assert all(td[a] == td[b] for a, b in zip(f, x))           # flat overnight
        prev = P30.index[f] - pd.Timedelta(minutes=P30.bar_min)
        assert all(r in sig_rows for r in P30.rows_at(prev))      # filled one bar after a signal
        assert (f[1:] >= x[:-1]).all()                            # no overlapping trades
