"""Synthetic market data with known properties, so tests never need a Terminal."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from varengine.config import load  # noqa: E402

ASOF = pd.Timestamp("2026-10-28")


@pytest.fixture(scope="session")
def market_cfg() -> dict:
    cfg = copy.deepcopy(load("market"))
    cfg["history"]["start"] = "2024-06-03"
    cfg["var"]["stressed_window"] = {"start": "2024-07-01", "end": "2024-12-31"}
    return cfg


@pytest.fixture(scope="session")
def book_cfg() -> dict:
    """book.yaml's defaults and assumed prices, with a FIXED trade list.

    The desk edits the live cargo and paper lists; tests must not move when it
    does. 24 cargoes, odd covered DES-DES, even None-DES, plus five paper trades.
    """
    cfg = copy.deepcopy(load("book"))
    cfg["placeholder"] = True     # a test book, never the desk's
    cfg["cargoes"]["list"] = [
        {"id": f"EG{i:02d}", "month": f"2027-{(i + 1) // 2:02d}", **({} if i % 2 else {"leg1": None})}
        for i in range(1, 25)]
    cfg["paper"] = [
        {"id": "P01", "hub": "TTF", "month": "2027-01", "side": "buy", "volume": 5, "unit": "lots", "price": 93.0},
        {"id": "P02", "hub": "TTF", "month": "2027-02", "side": "buy", "volume": 5, "unit": "lots", "price": 90.0},
        {"id": "P03", "hub": "JKM", "month": "2027-01", "side": "buy", "volume": 1500000, "unit": "MMBtu",
         "price": 32.0},
        {"id": "P04", "hub": "JKM", "month": "2027-07", "side": "sell", "volume": 1000000, "unit": "MMBtu",
         "price": 23.5},
        {"id": "P05", "hub": "HH", "month": "2027-06", "side": "buy", "volume": 2000000, "unit": "MMBtu",
         "price": 2.65},
    ]
    return cfg


def _curve(dates, months, level, vol, seed, absolute=False) -> pd.DataFrame:
    """Each contract random-walks on its own, starting at its own level, so a
    generic (rolling) series would jump at every month turn."""
    rng = np.random.default_rng(seed)
    rows = []
    for j, m in enumerate(months):
        expiry = (m - 1).to_timestamp(how="end")
        live = dates[dates <= expiry]
        if live.empty:
            continue
        steps = rng.normal(0.0, vol, len(live))
        start = level + j if not absolute else level - 0.1 * j
        path = start + np.cumsum(steps) if absolute else start * np.exp(np.cumsum(steps))
        rows.append(pd.DataFrame({"date": live, "delivery_month": m.strftime("%Y-%m"), "price": path}))
    return pd.concat(rows, ignore_index=True)


@pytest.fixture(scope="session")
def frames() -> dict[str, pd.DataFrame]:
    dates = pd.bdate_range("2024-06-03", ASOF)
    months = list(pd.period_range("2024-07", "2028-06", freq="M"))
    spark_months = months[:]
    fx = 1.10 * np.exp(np.cumsum(np.random.default_rng(9).normal(0.0, 0.004, len(dates))))
    return {
        "TTF": _curve(dates, months, 40.0, 0.03, 1),
        "JKM": _curve(dates, months, 13.0, 0.025, 2),
        "HH": _curve(dates, months, 3.0, 0.03, 3),
        "NWE_BASIS": _curve(dates, spark_months, -0.5, 0.05, 4, absolute=True),
        "FREIGHT_ATL": _curve(dates, spark_months, 60000.0, 0.04, 5),
        "EURUSD": pd.DataFrame({"date": dates, "price": fx}),
    }
