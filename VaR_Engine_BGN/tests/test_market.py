import numpy as np
import pandas as pd
import pytest

from varengine.market import MarketData, MarketDataError

ASOF = pd.Timestamp("2026-10-28")


def _cfg(market_cfg):
    cfg = {**market_cfg, "history": {**market_cfg["history"], "start": "2026-08-03"}}
    cfg["curves"] = {"TTF": market_cfg["curves"]["TTF"]}
    cfg["scalars"] = {}
    return cfg


def _rolling_frames():
    """Every contract grows exactly 1% a day, but each starts 20% above the
    previous month: a generic tenor series would show a 20% jump at each turn."""
    dates = pd.bdate_range("2026-08-03", ASOF)
    rows = []
    for j, m in enumerate(pd.period_range("2026-08", "2027-12", freq="M")):
        price = 50.0 * 1.2 ** j * np.exp(0.01 * np.arange(len(dates)))
        live = dates <= (m - 1).to_timestamp(how="end")
        rows.append(pd.DataFrame({"date": dates[live], "delivery_month": m.strftime("%Y-%m"),
                                  "price": price[live]}))
    return {"TTF": pd.concat(rows, ignore_index=True)}


def test_tenor_shocks_are_same_contract_returns_with_no_roll_jump(market_cfg):
    md = MarketData(_rolling_frames(), _cfg(market_cfg), ASOF)
    shocks, used = md.shocks(["TTF|2027-01", "TTF|2026-12"])
    np.testing.assert_allclose(shocks.to_numpy(), 0.01, atol=1e-12)   # never the 20% roll
    assert (used["TTF|2027-01"] == 3).all()


def test_expired_contract_falls_back_to_next_tenor_and_is_counted(market_cfg):
    frames = _rolling_frames()
    # Delete the Oct-26 contract's last 5 days: on those September days tenor 1
    # has no return and must be taken from tenor 2.
    ttf = frames["TTF"]
    drop = (ttf["delivery_month"] == "2026-10") & (ttf["date"] > "2026-09-23")
    frames["TTF"] = ttf[~drop]
    md = MarketData(frames, _cfg(market_cfg), ASOF)
    shocks, used = md.shocks(["TTF|2026-11"])          # tenor 1 from an October as-of
    sept_tail = used.loc["2026-09-24":"2026-09-30", "TTF|2026-11"]
    assert (sept_tail == 2).all()
    np.testing.assert_allclose(shocks.to_numpy(), 0.01, atol=1e-12)


def test_missing_level_raises(market_cfg):
    md = MarketData(_rolling_frames(), _cfg(market_cfg), ASOF)
    with pytest.raises(MarketDataError):
        md.levels(["TTF|2030-01"])
