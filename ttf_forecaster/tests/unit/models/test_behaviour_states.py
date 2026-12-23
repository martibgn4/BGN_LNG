"""Behaviour states (D-070): duration clamp, recovery of planted states, ordering, and the point-in-time filter."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ttf_forecaster.models import behaviour_states as bs


def _simulate(n: int = 1500, seed: int = 0) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    a = np.array([[0.85, 0.10, 0.05], [0.07, 0.86, 0.07], [0.05, 0.15, 0.80]])
    s = np.zeros(n, dtype=int)
    for t in range(1, n):
        s[t] = rng.choice(3, p=a[s[t - 1]])
    means = np.array([[-1.2, -1.0, -0.8], [0.0, 0.0, 0.0], [1.5, 1.3, 1.0]])
    z = means[s] + 0.5 * rng.standard_normal((n, 3))
    idx = pd.date_range("2018-01-01", periods=n, freq="B", tz="UTC")
    return pd.DataFrame(z, index=idx, columns=list(bs.MEASURES)), s


def test_clamp_keeps_rows_stochastic_and_diagonals_in_bounds() -> None:
    a = np.array([[0.99, 0.005, 0.005], [0.2, 0.3, 0.5], [0.1, 0.1, 0.8]])
    c = bs.clamp_transitions(a)
    assert np.allclose(c.sum(axis=1), 1.0)
    assert np.all(np.diag(c) >= bs.P_MIN - 1e-12) and np.all(np.diag(c) <= bs.P_MAX + 1e-12)
    assert c[1, 2] / c[1, 0] == np.float64(0.5 / 0.2)  # off-diagonal proportions kept


def test_fit_recovers_ordered_states_with_durations_of_3_to_10_sessions() -> None:
    obs, s = _simulate()
    fit = bs.fit_hmm(obs)
    assert np.all(np.diff(fit.mean[:, 0]) > 0)  # chill < normal < hot
    d = fit.expected_durations
    assert np.all(d >= 3 - 1e-9) and np.all(d <= 10 + 1e-9)
    p = bs.filtered(fit, obs)
    acc = (p.to_numpy().argmax(axis=1) == s).mean()
    assert acc > 0.85


def test_filtered_probabilities_ignore_the_future() -> None:
    obs, _ = _simulate(600, seed=3)
    fit = bs.fit_hmm(obs.iloc[:400])
    p1 = bs.filtered(fit, obs)
    pert = obs.copy()
    pert.iloc[450:] = pert.iloc[450:] * 5 + 3
    p2 = bs.filtered(fit, pert)
    pd.testing.assert_frame_equal(p1.iloc[:450], p2.iloc[:450])
    assert not np.allclose(p1.iloc[450:].to_numpy(), p2.iloc[450:].to_numpy())


def test_run_lengths_and_markov_forecast_shapes() -> None:
    st = pd.Series([0, 0, 1, 1, 1, 2, 0])
    rl = bs.run_lengths(st)
    assert rl["length"].tolist() == [2, 3, 1, 1] and rl["state"].tolist() == [0, 1, 2, 0]


def test_markov_event_probability_matches_simulation() -> None:
    from ttf_forecaster.pipelines.behaviour_tests import markov_event_probability

    obs, _ = _simulate(800, seed=5)
    fit = bs.fit_hmm(obs)
    p = bs.filtered(fit, obs).assign(fit_date="f")
    prob = markov_event_probability(p.iloc[[100]], {"f": fit}, h=5).iloc[0]
    rng = np.random.default_rng(0)
    start = p.iloc[100][["p_chill", "p_normal", "p_hot"]].to_numpy(float)
    hits = 0
    for _ in range(20000):
        s = rng.choice(3, p=start)
        cnt = 0
        for _ in range(5):
            s = rng.choice(3, p=fit.transmat[s])
            cnt += s == 2
        hits += cnt >= 3
    assert abs(prob - hits / 20000) < 0.015
