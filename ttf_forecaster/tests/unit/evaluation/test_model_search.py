"""Model search (D-064): spec grid size, filename safety, and the frozen-top-list guard."""
from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from ttf_forecaster.pipelines import model_search as ms


def test_grid_has_one_spec_per_target_feature_set_model_and_sample() -> None:
    g = ms.spec_grid()
    assert len(g) == 5 * 4 * 7 * 3 + 2 * 4 * 2 * 3 == 468
    assert len({s["id"] for s in g}) == len(g)
    assert all("|" not in ms._fname(s["id"]) and "|" not in ms._show(s["id"]) for s in g)


def test_confirm_refuses_a_top_list_changed_after_freezing(tmp_path: Path) -> None:
    blob = '{"T3_h5": ["T3_h5|P|ridge|long_exp"]}'
    (tmp_path / "top_specs.json").write_text(blob)
    (tmp_path / "top_specs.sha256").write_text(hashlib.sha256(b"something else").hexdigest())
    with pytest.raises(RuntimeError, match="changed after it was frozen"):
        ms.confirm(tmp_path)


def test_search_period_ends_before_the_confirmation_and_the_holdout() -> None:
    from ttf_forecaster.settings import load_config

    holdout = load_config("backtests")["holdout"]["start"]
    assert ms.SEARCH_END.tz_convert("Europe/Amsterdam").strftime("%Y-%m-%d") < holdout
