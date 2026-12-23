"""The bench must reward real information, ignore noise, and not leak."""

import numpy as np
import pandas as pd
import pytest

from OilRouteModel import bench as B

IDX = pd.bdate_range("2016-01-01", periods=1600)


def series(seed=0):
    r = np.random.default_rng(seed)
    return pd.Series(np.cumsum(r.normal(0, 1, len(IDX))), index=IDX, name="y")


def test_target_diff_and_log():
    y = pd.Series([1.0, 2.0, 4.0, 8.0], index=IDX[:4])
    assert B.target(y, 1).tolist()[:3] == [1.0, 2.0, 4.0]
    assert np.allclose(B.target(y, 2, "log").dropna(), np.log(4))


def test_noise_feature_has_no_skill():
    y = series()
    X = pd.DataFrame({"noise": np.random.default_rng(1).normal(size=len(IDX))}, index=IDX)
    r = B.run(y, 10, X, models={"ridge": B.ridge()})
    assert abs(r.metrics.loc["ridge", "skill_vs_rw"]) < 0.05
    assert r.metrics.loc["ridge", "dm_p_vs_rw"] > 0.01


def test_known_future_is_found():
    """A feature carrying the realised change must score high: proves the plumbing works."""
    y = series()
    X = pd.DataFrame({"peek": B.target(y, 10)}, index=IDX)
    r = B.run(y, 10, X, models={"ridge": B.ridge(0.1)})
    assert r.metrics.loc["ridge", "skill_vs_rw"] > 0.8


def test_own_lags_capture_mean_reversion():
    r = np.random.default_rng(2)
    v = np.zeros(len(IDX))
    for i in range(1, len(IDX)):
        v[i] = 0.9 * v[i - 1] + r.normal()
    res = B.run(pd.Series(v, index=IDX, name="ou"), 5)
    assert res.metrics.loc["own_lags", "skill_vs_rw"] > 0.1


def test_forward_benchmark_and_same_origins():
    y = series(3)
    fwd = B.target(y, 5) * 0.5 + np.random.default_rng(4).normal(0, 1, len(IDX))
    r = B.run(y, 5, forward=fwd.where(IDX.year > 2016))
    assert {"forward", "forward_fit", "rw", "own_lags"} <= set(r.metrics.index)
    assert r.metrics["n"].nunique() == 1
    assert r.metrics.loc["forward", "skill_vs_rw"] > 0


def test_too_short_raises():
    with pytest.raises(ValueError):
        B.run(series()[:300], 5)
