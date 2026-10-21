"""configs/hypotheses.yaml (D-058): every entry is runnable by the general real runner, and H1 reproduces the
configuration that produced the recorded H1 result (D-037)."""
from __future__ import annotations

import inspect

import pytest

from ttf_forecaster.features.registry import FAMILIES
from ttf_forecaster.pipelines.real_run import hypothesis
from ttf_forecaster.settings import load_config
from ttf_forecaster.targets import futures_targets

CFG = load_config("hypotheses")


@pytest.mark.parametrize("name", sorted(CFG))
def test_entry_is_complete_and_names_known_families_and_builders(name: str) -> None:
    spec = hypothesis(name)
    assert spec["title"] and spec["report"].startswith("outputs/") and spec["horizons"]
    assert spec["first_origin"] < load_config("backtests")["holdout"]["start"]
    ev = spec["evaluation"]
    known = set(FAMILIES) | {"ar"}
    assert set(ev["feature_families"]) <= known
    assert set(ev.get("price_only_families", [])) <= known
    tgt = spec.get("target") or {}
    builder = getattr(futures_targets, f"build_{tgt.get('builder', 'm1_logret')}")
    params = inspect.signature(builder).parameters
    assert set(tgt.get("builder_kwargs") or {}) <= set(params)


def test_h1_entry_matches_the_configuration_of_the_recorded_h1_result() -> None:
    pipe = load_config("pipeline")
    h1 = hypothesis("H1")
    assert h1["evaluation"]["feature_families"] == pipe["evaluation"]["feature_families"]
    assert h1["first_origin"] == pipe["real"]["first_origin"]
    assert h1["horizons"] == pipe["real"]["horizons"]


def test_cross_commodity_counts_as_price_information_in_h3() -> None:
    # feature_signs.md: every cross_commodity__* spread against TTF is price information (H0 twin).
    for name in ("H3", "H3_T7a"):
        ev = hypothesis(name)["evaluation"]
        assert "cross_commodity" in ev["feature_families"] and "cross_commodity" in ev["price_only_families"]
        assert "lng" in ev["feature_families"] and "lng" not in ev["price_only_families"]


def test_unknown_hypothesis_is_refused() -> None:
    with pytest.raises(KeyError, match="unknown hypothesis"):
        hypothesis("H99")
