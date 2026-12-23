import math

import numpy as np
import pandas as pd

from varengine import risk


def test_var_99_of_250_is_third_worst_day():
    pnl = np.arange(250, dtype=float) - 100.0          # worst -100, -99, -98 ...
    assert risk.var(pnl, 0.99, "lower") == 98.0


def test_es_is_mean_of_worst_tail_and_exceeds_var():
    pnl = np.random.default_rng(0).standard_t(4, 250)
    es = risk.expected_shortfall(pnl, 0.975)
    worst7 = np.sort(pnl)[:7]
    assert math.isclose(es, -worst7.mean())
    assert es >= risk.var(pnl, 0.975, "lower")


def test_component_es_adds_up_to_total_es():
    rng = np.random.default_rng(1)
    parts = pd.DataFrame(rng.normal(size=(250, 3)), columns=["a", "b", "c"])
    comp = risk.component_es(parts, 0.975)
    total_es = risk.expected_shortfall(parts.sum(axis=1).to_numpy(), 0.975)
    assert math.isclose(comp["TOTAL"], total_es)
    assert math.isclose(comp.drop("TOTAL").sum(), total_es)


def test_diversification_is_never_positive_for_var_of_sum_of_two_halves():
    rng = np.random.default_rng(2)
    x = rng.normal(size=250)
    parts = pd.DataFrame({"a": x, "b": x})             # perfectly correlated: no diversification
    table = risk.standalone_table(parts, [0.99], 0.975, "lower")
    assert math.isclose(table.loc["diversification", "VaR99%"], 0.0, abs_tol=1e-9)


def test_kupiec_zero_exceptions_in_250_at_99():
    # LR = -2 * 250 * ln(0.99) = 5.025 -> p = 0.025
    assert math.isclose(risk.kupiec_pof(0, 250, 0.99), 0.0250, abs_tol=5e-4)
    assert risk.kupiec_pof(3, 250, 0.99) > 0.5


def test_delta_normal_matches_normal_quantile():
    rng = np.random.default_rng(3)
    changes = pd.DataFrame({"f": rng.normal(0.0, 2.0, 100_000)})
    v = risk.delta_normal_var(pd.Series({"f": 10.0}), changes, 0.99)
    assert math.isclose(v, 2.3263 * 20.0, rel_tol=0.01)


def test_backtest_counts_exceptions_and_zones():
    rng = np.random.default_rng(4)
    pnl = pd.Series(rng.normal(size=600), index=pd.bdate_range("2024-01-01", periods=600))
    summary, detail = risk.backtest(pnl, 250, 250, 0.99, "lower", 4, 9)
    assert summary["days"] == 250 == len(detail)
    assert summary["exceptions"] == int(detail["exception"].sum())
    assert summary["zone"] in {"green", "yellow", "red"}
