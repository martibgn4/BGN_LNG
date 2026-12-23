"""Market-behaviour states "chill / normal / hot" (D-070): a 3-state Gaussian HMM whose episodes last 3 to 10 sessions.

Inputs are relative behaviour measures from the point-in-time feature matrix (one row per origin). The HMM is fitted by
Baum-Welch EM with every self-transition clamped to [2/3, 0.9] after each M-step (expected episode 3-10 sessions). The
point-in-time schedule refits every 1 January / 1 July on observations strictly before that date, and the FILTERED
probabilities (forward recursion only) of the next half-year use that fit. Smoothed states are never produced here.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ttf_forecaster.models.regimes import forward_filter

STATES = ("chill", "normal", "hot")
P_MIN, P_MAX = 2.0 / 3.0, 0.9  # self-transition bounds -> expected duration 3..10 sessions
MEASURES = ("rel_vol", "shock", "curve_act")


def behaviour_measures(x: pd.DataFrame, window: int = 250) -> pd.DataFrame:
    """Daily relative measures (D-070), each known at the origin. Rows with any NaN are left NaN."""
    rv5, rv60, r1 = x["price__rvol_5d"], x["price__rvol_60d"], x["price__ret_1d"]
    med_rv5 = rv5.shift(1).rolling(window, min_periods=window // 2).median()
    rel_vol = np.log(rv5 / med_rv5)
    daily_sd = (rv60 / np.sqrt(252.0)).where(rv60 > 0)
    shock = np.log((r1.abs().rolling(3, min_periods=3).mean() / daily_sd).clip(lower=1e-3))
    roll = (x["calendar__bdays_to_front_expiry"].diff() > 0) | (x["calendar__bdays_to_prompt_expiry"].diff() > 0)
    dspread = x["curve__m1_m2"].diff().abs().where(~roll)  # a roll day's change compares two different contracts
    act = dspread.rolling(5, min_periods=4).mean()
    med_act = act.shift(1).rolling(window, min_periods=window // 2).median()
    curve_act = np.log((act / med_act).clip(lower=1e-3))
    out = pd.DataFrame({"rel_vol": rel_vol, "shock": shock, "curve_act": curve_act}, index=x.index)
    return out.replace([np.inf, -np.inf], np.nan)


@dataclass
class HMMFit:
    mean: np.ndarray       # (K, D) on standardised measures
    var: np.ndarray        # (K, D)
    transmat: np.ndarray   # (K, K)
    startprob: np.ndarray  # (K,)
    mu: np.ndarray         # (D,) standardisation (training window)
    sd: np.ndarray         # (D,)
    loglik: float
    n_train: int

    @property
    def expected_durations(self) -> np.ndarray:
        return 1.0 / (1.0 - np.diag(self.transmat))

    def log_emission(self, z: np.ndarray) -> np.ndarray:
        d = z[:, None, :] - self.mean[None, :, :]
        return -0.5 * (np.log(2 * np.pi * self.var)[None] + d * d / self.var[None]).sum(axis=2)


def clamp_transitions(a: np.ndarray, p_min: float = P_MIN, p_max: float = P_MAX) -> np.ndarray:
    """Clamp every diagonal to [p_min, p_max]; rescale each row's off-diagonals to keep it stochastic."""
    out = a.copy()
    k = len(a)
    for i in range(k):
        d = float(np.clip(a[i, i], p_min, p_max))
        off = np.delete(a[i], i)
        off = off / off.sum() if off.sum() > 0 else np.full(k - 1, 1.0 / (k - 1))
        out[i] = np.insert(off * (1.0 - d), i, d)
    return out


def fit_hmm(obs: pd.DataFrame, k: int = 3, n_iter: int = 200, tol: float = 1e-5, seed: int = 0) -> HMMFit:
    """Baum-Welch with the duration clamp; states ordered by the mean of the first measure (chill < normal < hot)."""
    z_raw = obs.dropna().to_numpy(float)
    mu, sd = z_raw.mean(axis=0), z_raw.std(axis=0)
    sd[sd == 0] = 1.0
    z = (z_raw - mu) / sd
    t_len, dim = z.shape
    q = np.quantile(z[:, 0], np.linspace(0.15, 0.85, k))  # initial means along relative vol
    mean = np.array([z[np.argsort(np.abs(z[:, 0] - qi))[: max(10, t_len // (3 * k))]].mean(axis=0) for qi in q])
    var = np.tile(z.var(axis=0), (k, 1))
    a = clamp_transitions(np.full((k, k), 0.1 / (k - 1)) + np.eye(k) * (0.9 - 0.1 / (k - 1)))
    pi = np.full(k, 1.0 / k)
    prev = -np.inf
    for _ in range(n_iter):
        le = HMMFit(mean, var, a, pi, mu, sd, 0.0, t_len).log_emission(z)
        m = le.max(axis=1, keepdims=True)
        e = np.exp(le - m)
        alpha, c = np.empty((t_len, k)), np.empty(t_len)
        prior = pi
        for t in range(t_len):
            w = prior * e[t]
            c[t] = w.sum()
            alpha[t] = w / c[t]
            prior = alpha[t] @ a
        beta = np.ones((t_len, k))
        for t in range(t_len - 2, -1, -1):
            beta[t] = (a @ (e[t + 1] * beta[t + 1])) / c[t + 1]
        gamma = alpha * beta
        gamma /= gamma.sum(axis=1, keepdims=True)
        xi = np.zeros((k, k))
        for t in range(t_len - 1):
            x_ = alpha[t][:, None] * a * (e[t + 1] * beta[t + 1])[None, :] / c[t + 1]
            xi += x_ / x_.sum()
        loglik = float(np.log(c).sum() + m.sum())
        pi = gamma[0]
        a = clamp_transitions(xi / xi.sum(axis=1, keepdims=True))
        w = gamma.sum(axis=0)
        mean = (gamma.T @ z) / w[:, None]
        var = np.maximum((gamma.T @ (z * z)) / w[:, None] - mean ** 2, 1e-3)
        if abs(loglik - prev) < tol * max(1.0, abs(prev)):
            break
        prev = loglik
    order = np.argsort(mean[:, 0])
    return HMMFit(mean[order], var[order], a[np.ix_(order, order)], pi[order], mu, sd, loglik, t_len)


def filtered(fit: HMMFit, obs: pd.DataFrame) -> pd.DataFrame:
    """Filtered P(state | measures up to t) for every row; NaN-measure rows carry the one-step prediction."""
    z = ((obs.to_numpy(float) - fit.mu) / fit.sd)
    le = np.zeros((len(z), len(STATES)))
    ok = np.isfinite(z).all(axis=1)
    le[ok] = fit.log_emission(z[ok])  # rows with missing measures: flat emission -> prediction step only
    p = forward_filter(le, fit.startprob, fit.transmat)
    return pd.DataFrame(p, index=obs.index, columns=[f"p_{s}" for s in STATES])


def refit_dates(index: pd.DatetimeIndex, first: str = "2018-01-01") -> list[pd.Timestamp]:
    local = index.tz_convert("Europe/Amsterdam")
    start, end = pd.Timestamp(first, tz="Europe/Amsterdam"), local.max()
    return [d for d in pd.date_range(start, end + pd.offsets.MonthBegin(6), freq="6MS", tz="Europe/Amsterdam")
            if d <= end]


def pit_states(x: pd.DataFrame, first_fit: str = "2018-01-01") -> tuple[pd.DataFrame, dict[str, HMMFit]]:
    """Point-in-time filtered state probabilities for every origin from ``first_fit`` (refit each half-year on data
    strictly before), plus the fits. Columns p_chill, p_normal, p_hot, state (argmax), days_in_state, fit_date."""
    meas = behaviour_measures(x)
    dates = refit_dates(meas.index, first_fit)
    local = meas.index.tz_convert("Europe/Amsterdam")
    parts, fits = [], {}
    for i, d in enumerate(dates):
        nxt = dates[i + 1] if i + 1 < len(dates) else None
        train = meas.loc[local < d]
        if train.dropna().shape[0] < 250:
            continue
        fit = fit_hmm(train)
        fits[d.strftime("%Y-%m-%d")] = fit
        upto = meas.loc[local < nxt] if nxt is not None else meas
        p = filtered(fit, upto.loc[upto.index >= meas.index[meas.notna().all(axis=1)][0]])
        loc_p = p.index.tz_convert("Europe/Amsterdam")
        sel = p.loc[(loc_p >= d) & ((loc_p < nxt) if nxt is not None else True)]
        parts.append(sel.assign(fit_date=d.strftime("%Y-%m-%d")))
    out = pd.concat(parts).sort_index()
    out["state"] = out[[f"p_{s}" for s in STATES]].to_numpy().argmax(axis=1)
    run = (out["state"] != out["state"].shift()).cumsum()
    out["days_in_state"] = out.groupby(run).cumcount() + 1
    return out, fits


def run_lengths(states: pd.Series) -> pd.DataFrame:
    """Lengths (sessions) of consecutive runs of each state."""
    v = pd.Series(np.asarray(states), name="s")
    g = (v != v.shift()).cumsum().rename("run")
    runs = v.groupby(g).agg(["first", "size"]).reset_index(drop=True)
    return runs.rename(columns={"first": "state", "size": "length"})


def markov_hot_forecast(p: pd.DataFrame, fits: dict[str, HMMFit], h: int) -> pd.Series:
    """The HMM's own forecast of the share of 'hot' sessions in t+1..t+h (benchmark for R4)."""
    out = pd.Series(np.nan, index=p.index)
    for fd, fit in fits.items():
        rows = p["fit_date"] == fd
        if not rows.any():
            continue
        prob = p.loc[rows, [f"p_{s}" for s in STATES]].to_numpy()
        acc, cur = np.zeros(len(prob)), prob
        for _ in range(h):
            cur = cur @ fit.transmat
            acc += cur[:, 2]
        out.loc[rows] = acc / h
    return out
