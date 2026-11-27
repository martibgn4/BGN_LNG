"""Discipline tests for the exploration code: search/confirm split, vol target,
causality of the extra feature families."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ipf import config, instruments as I

RAW = Path(config.data_cfg()["raw_dir"])
pytestmark = pytest.mark.skipif(not (RAW / "TTF_intraday_data.csv").exists(), reason="no raw data")


@pytest.fixture(scope="module")
def P30():
    from ipf.data.panel import build_panel
    return build_panel("p30")


def test_search_and_confirm_folds_disjoint():
    from ipf import search
    for pn in ("p30", "p10"):
        se = pd.Timestamp(config.experiment_cfg()["search_end"][pn], tz="UTC")
        s = search.stage_folds(pn, 60, "search")
        c = search.stage_folds(pn, 60, "confirm")
        assert s and c
        assert all(f.test_start < se for f in s) and all(f.test_start >= se for f in c)
        P = search.panel(pn)
        assert all(P.index[f.test].max() < se for f in s)


def test_paper_fold_purged(P30):
    from ipf.evaluation import splits
    p0 = splits.paper_start()
    assert p0 > splits.holdout_start()
    (f,) = splits.folds(P30.index, "p30", 60, 30, paper=True)
    assert P30.index[f.train].max() < p0 - pd.Timedelta(minutes=60)
    assert not f.test.any() or P30.index[f.test].min() >= p0


def test_vol_target_inside_session(P30):
    from ipf import vol
    ins = I.get("HH_M1")
    rv = vol.rv_target(P30, ins, 120)
    ok = np.isfinite(rv)
    core = ins.in_core(P30)
    end = P30.shift_rows(120)
    assert core[ok].all() and (end[ok] >= 0).all() and core[end[ok]].all()
    assert (rv[ok] > 0).all()


def _truncated(P, cut):
    from ipf.data.panel import build_panel
    Q = build_panel(P.name)
    keep = Q.index <= cut
    Q.index = Q.index[keep]
    for c in Q.comms.values():
        for f in ("price", "fresh", "volume", "vwap", "high", "low", "open", "ntrades", "regime",
                  "in_core", "trade_date"):
            setattr(c, f, getattr(c, f)[keep])
    return Q


@pytest.mark.parametrize("family", ["curve", "xresid", "flow", "back", "levels", "dist", "closed", "event"])
def test_extra_families_do_not_look_ahead(P30, family):
    from ipf.features import extra
    cut = P30.index[len(P30.index) * 2 // 3]
    Q = _truncated(P30, cut)
    for name in ("TTF_M1M2", "TTF_HH_M1"):
        ins = I.get(name)
        full = extra.build_extra(P30, ins, [family]).loc[:cut]
        trunc = extra.build_extra(Q, ins, [family])
        pd.testing.assert_frame_equal(full, trunc, check_exact=False, rtol=1e-8, atol=1e-10)
