"""H5 scoring (D-060): QLIKE, DM on a loss differential, and a synthetic smoke run of evaluate_vol (SYNTHETIC)."""
from __future__ import annotations

import numpy as np
import pytest

from ttf_forecaster.data.synthetic import SyntheticConfig
from ttf_forecaster.evaluation.statistical_tests import dm_from_loss_differential, qlike
from ttf_forecaster.pipelines.real_vol import evaluate_vol, render
from tests.unit.features.helpers import bundle


def test_qlike_is_zero_at_a_perfect_forecast_and_penalises_under_forecasts_more() -> None:
    assert qlike(np.array([0.5]), np.array([0.5]))[0] == pytest.approx(0.0)
    under = qlike(np.array([0.5]), np.array([0.25]))[0]
    over = qlike(np.array([0.5]), np.array([1.0]))[0]
    assert under > over > 0
    assert np.isnan(qlike(np.array([0.5]), np.array([0.0]))[0])


def test_dm_on_a_loss_differential_detects_a_uniformly_better_model() -> None:
    rng = np.random.default_rng(0)
    d = -0.05 + 0.01 * rng.standard_normal(400)  # model loss always lower
    assert dm_from_loss_differential(d, 5).p_value < 1e-6
    assert dm_from_loss_differential(-d, 5).p_value > 0.99


def test_evaluate_vol_runs_end_to_end_on_a_synthetic_bundle() -> None:
    b = bundle(SyntheticConfig(start="2019-01-02", end="2022-12-30", seed=3))
    spec = {"first_origin": "2019-06-01", "feature_params": {"price": {"vol_windows": [1, 5, 20, 22, 60]}},
            "vol": {"trailing": {"5": "price__rvol_5d"}, "har_log_floor": 0.01,
                    "har_columns": ["price__rvol_1d", "price__rvol_5d", "price__rvol_22d"]},
            "evaluation": {"feature_families": ["price", "curve", "calendar"],
                           "price_only_families": ["price", "calendar"], "exclude_prefixes": []}}
    r = evaluate_vol(b, spec, horizon=5, label="synthetic_h5")
    assert r.n_folds >= 2 and r.best_benchmark in ("trailing_vol", "har")
    assert set(r.pooled_qlike) == {"ridge", "lightgbm", "ridge_price_only", "trailing_vol", "har"}
    assert all(np.isfinite(v) and v >= 0 for v in r.pooled_qlike.values())
    assert set(r.verdict) == {"ridge", "lightgbm"}
    assert "QLIKE" in render([r], "SYNTHETIC smoke")


def test_log_har_with_a_floor_accepts_zero_return_days() -> None:
    import pandas as pd

    from ttf_forecaster.models.interface import make_model

    rng = np.random.default_rng(1)
    idx = pd.date_range("2022-01-03", periods=300, freq="B", tz="UTC")
    X = pd.DataFrame({"d": np.abs(rng.normal(0.4, 0.2, 300)), "w": rng.uniform(0.2, 0.8, 300),
                      "m": rng.uniform(0.3, 0.7, 300)}, index=idx)
    X.iloc[::7, 0] = 0.0  # unchanged settles: |r| = 0
    y = pd.Series(rng.uniform(0.2, 0.9, 300), index=idx)
    with pytest.raises(Exception, match="strictly positive"):
        make_model("har", horizon=5, rv_columns=["d", "w", "m"], log=True).fit(X, y)
    m = make_model("har", horizon=5, rv_columns=["d", "w", "m"], log=True, log_floor=0.01).fit(X, y)
    assert np.isfinite(m.predict(X)).all() and (m.predict(X) > 0).all()


def test_har_ridge_reduces_to_har_when_the_extra_features_are_noise() -> None:
    import pandas as pd

    from ttf_forecaster.models.interface import make_model

    rng = np.random.default_rng(2)
    n = 600
    idx = pd.date_range("2021-01-04", periods=n, freq="B", tz="UTC")
    X = pd.DataFrame({"d": rng.uniform(0.2, 1.0, n), "w": rng.uniform(0.2, 1.0, n), "m": rng.uniform(0.2, 1.0, n),
                      "noise1": rng.standard_normal(n), "noise2": rng.standard_normal(n)}, index=idx)
    y_log = 0.1 + 0.3 * np.log(X["d"]) + 0.4 * np.log(X["w"]) + 0.2 * np.log(X["m"]) + 0.05 * rng.standard_normal(n)
    har = make_model("har", horizon=5, rv_columns=["d", "w", "m"], log=True, log_floor=0.01)
    hr = make_model("har_ridge", horizon=5, rv_columns=["d", "w", "m"])
    har.fit(X.iloc[:500], np.exp(y_log.iloc[:500]))
    hr.fit(X.iloc[:500], y_log.iloc[:500])
    p_har = np.log(har.predict(X.iloc[500:]).to_numpy())
    p_hr = hr.predict(X.iloc[500:]).to_numpy()
    assert np.max(np.abs(p_hr - p_har)) < 0.05  # the ridge stage adds ~nothing on pure noise
