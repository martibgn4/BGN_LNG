"""Shared walk-forward bench for oil freight and crude-differential forecasts.

Every number the route models report comes from ``run``. The protocol, and why:

  target          change over h business days of the series as quoted: a level change for
                  $/bbl differentials (``kind="diff"``), a log change for freight
                  (``kind="log"``). Forecasting the level just rewards persistence.
  expanding       at this signal-to-noise a rolling window mostly estimates noise.
  purge = h       the label of origin t is only known at t+h; a training origin within h
                  days of the test block has seen part of it. Dropped.
  embargo         a few more days dropped, so slow features cannot carry test information.
  refit monthly   every ``step`` business days.
  same origins    every model and benchmark is scored on the identical set of origins.

Benchmarks, always reported:
  rw              no change.
  own_lags        ridge on the target's own past only (lagged 1/5/21-day changes and the
                  gap to its 63-day mean). Persistence and mean reversion in an assessed
                  series are cheap to get and partly reporting smoothing: a feature set
                  earns its place only by beating this.
  forward         the change the market curve implies at the origin, if one is given
                  (raw, and ``forward_fit``: OLS-scaled on the training window).

Skill = 1 - RMSE(model) / RMSE(benchmark). Diebold-Mariano with Newey-West (h-1 lags),
because overlapping h-day targets make naive t-stats far too confident.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

MIN_TRAIN = 504      # two years of business days before the first forecast
STEP = 21            # refit monthly
EMBARGO = 5
OWN_LAG_ALPHA = 10.0


# --- targets and the own-lags benchmark ---------------------------------------------------

def target(y: pd.Series, h: int, kind: str = "diff") -> pd.Series:
    """Change from t to t+h, indexed at t (the origin). NaN where t+h is not observed."""
    y = y.astype(float)
    if kind == "log":
        y = np.log(y.where(y > 0))
    elif kind != "diff":
        raise ValueError(f"kind must be 'diff' or 'log', not {kind!r}")
    return y.shift(-h) - y


def own_lag_features(y: pd.Series, kind: str = "diff") -> pd.DataFrame:
    """Only the target's own past, known at t."""
    z = np.log(y.where(y > 0)) if kind == "log" else y.astype(float)
    return pd.DataFrame({
        "own_d1": z.diff(1), "own_d5": z.diff(5), "own_d21": z.diff(21),
        "own_gap63": z - z.rolling(63, min_periods=40).mean(),
    })


def ridge(alpha: float = 10.0) -> Callable[[], object]:
    return lambda: make_pipeline(StandardScaler(), Ridge(alpha=alpha))


# --- metrics ------------------------------------------------------------------------------

def hit_rate(a: np.ndarray, p: np.ndarray) -> float:
    m = (np.sign(a) != 0) & (np.sign(p) != 0)
    return float((np.sign(a[m]) == np.sign(p[m])).mean()) if m.any() else float("nan")


def ic(a: np.ndarray, p: np.ndarray) -> float:
    if len(a) < 3 or np.std(p) == 0:
        return float("nan")
    return float(stats.spearmanr(a, p)[0])


def newey_west_se(x: np.ndarray, lags: int) -> float:
    n = len(x)
    if n < 2:
        return float("nan")
    c = x - x.mean()
    total = float(c @ c / n)
    for k in range(1, min(lags, n - 1) + 1):
        total += 2.0 * (1.0 - k / (lags + 1.0)) * float(c[k:] @ c[:-k] / n)
    return float(np.sqrt(total / n)) if total > 0 else float("nan")


def diebold_mariano(a, p_model, p_bench, h: int) -> tuple[float, float]:
    """Negative statistic = the model has the smaller squared error."""
    d = (a - p_model) ** 2 - (a - p_bench) ** 2
    se = newey_west_se(d, max(h - 1, 0))
    if not np.isfinite(se) or se == 0:
        return float("nan"), float("nan")
    s = float(d.mean() / se)
    return s, float(2 * (1 - stats.norm.cdf(abs(s))))


def rmse(a, p) -> float:
    return float(np.sqrt(np.mean((a - p) ** 2)))


# --- the walk -------------------------------------------------------------------------------

@dataclass
class Result:
    name: str
    h: int
    predictions: pd.DataFrame            # index = origin; 'actual' + one column per model
    metrics: pd.DataFrame                # one row per model
    by_year: pd.DataFrame                # skill vs own_lags and rw by calendar year
    coefs: dict[str, pd.DataFrame] = field(default_factory=dict)

    def headline(self, model: str) -> dict:
        r = self.metrics.loc[model]
        return {"target": self.name, "h": self.h, "model": model, "n": int(r["n"]),
                "skill_vs_rw": r["skill_vs_rw"], "skill_vs_own": r["skill_vs_own_lags"],
                "skill_vs_fwd": r.get("skill_vs_forward", np.nan), "dm_p_vs_own": r["dm_p_vs_own"],
                "hit": r["hit_rate"]}


def run(y: pd.Series, h: int, X: pd.DataFrame | None = None, *, kind: str = "diff",
        models: dict[str, Callable[[], object]] | None = None, forward: pd.Series | None = None,
        name: str | None = None, min_train: int = MIN_TRAIN, step: int = STEP,
        embargo: int = EMBARGO, own_lags: bool = True) -> Result:
    """Walk-forward test of ``models`` (name -> factory of an sklearn-style regressor) fitted on
    X (features known at each origin; own-lag features are added automatically) to predict
    ``target(y, h, kind)``. ``forward``: the market-implied change at each origin, same units."""
    name = name or str(y.name)
    yt = target(y, h, kind)
    own = own_lag_features(y, kind)
    feats = own if X is None else X.join(own, how="left")
    feats = feats.replace([np.inf, -np.inf], np.nan)
    ok = yt.notna() & feats.notna().all(axis=1)
    if forward is not None:
        forward = forward.reindex(yt.index)
        ok &= forward.notna()
    origins = yt.index[ok.reindex(yt.index).fillna(False).to_numpy()]
    if len(origins) <= min_train + h + embargo:
        raise ValueError(f"{name} h={h}: {len(origins)} usable origins, need more than "
                         f"{min_train + h + embargo}. Not fitted.")
    Xo, yo = feats.loc[origins], yt.loc[origins]
    own_cols = list(own.columns)
    models = dict(models or {})
    if own_lags:
        models = {"own_lags": ridge(OWN_LAG_ALPHA), **models}
    preds = {m: pd.Series(np.nan, index=origins) for m in [*models, "rw"]}
    if forward is not None:
        preds["forward"] = forward.loc[origins].astype(float)
        preds["forward_fit"] = pd.Series(np.nan, index=origins)
    coefs: dict[str, list] = {m: [] for m in models}
    gap = h + embargo
    for start in range(min_train, len(origins), step):
        test = origins[start:start + step]
        cut = start - gap
        if cut < min_train // 2:
            continue
        train = origins[:cut]
        # The purge, made explicit: no training label window may reach the first test origin.
        assert train[-1] < test[0]
        for m, factory in models.items():
            cols = own_cols if m == "own_lags" else list(Xo.columns)
            est = factory().fit(Xo.loc[train, cols].to_numpy(), yo.loc[train].to_numpy())
            preds[m].loc[test] = est.predict(Xo.loc[test, cols].to_numpy())
            lin = est[-1] if hasattr(est, "__getitem__") else est
            if hasattr(lin, "coef_"):
                coefs[m].append(pd.Series(np.ravel(lin.coef_), index=cols, name=test[0]))
        preds["rw"].loc[test] = 0.0
        if forward is not None:
            f_tr, y_tr = forward.loc[train].to_numpy(float), yo.loc[train].to_numpy(float)
            beta = float(f_tr @ y_tr / (f_tr @ f_tr)) if (f_tr @ f_tr) > 0 else 0.0
            preds["forward_fit"].loc[test] = beta * forward.loc[test].to_numpy(float)
    P = pd.DataFrame(preds)
    P["actual"] = yo
    P = P.dropna(subset=[c for c in P.columns if c not in ("actual",)] + ["actual"], how="any")
    a = P["actual"].to_numpy(float)
    bench = {"rw": P["rw"].to_numpy(float)}
    if "own_lags" in P:
        bench["own_lags"] = P["own_lags"].to_numpy(float)
    if "forward" in P:
        bench["forward"] = P["forward"].to_numpy(float)
    rows = []
    for m in [c for c in P.columns if c != "actual"]:
        p = P[m].to_numpy(float)
        row = {"model": m, "n": len(P), "rmse": rmse(a, p), "hit_rate": hit_rate(a, p), "ic": ic(a, p)}
        for b, pb in bench.items():
            row[f"skill_vs_{b}"] = 1 - row["rmse"] / rmse(a, pb)
        row["dm_p_vs_rw"] = diebold_mariano(a, p, bench["rw"], h)[1]
        if "own_lags" in bench:
            row["dm_p_vs_own"] = diebold_mariano(a, p, bench["own_lags"], h)[1]
        if "forward" in bench:
            row["dm_p_vs_fwd"] = diebold_mariano(a, p, bench["forward"], h)[1]
        rows.append(row)
    metrics = pd.DataFrame(rows).set_index("model")
    yr = []
    for year, g in P.groupby(P.index.year):
        ga = g["actual"].to_numpy(float)
        for m in [c for c in P.columns if c != "actual"]:
            r = {"year": year, "model": m, "n": len(g),
                 "skill_vs_rw": 1 - rmse(ga, g[m].to_numpy(float)) / rmse(ga, g["rw"].to_numpy(float))}
            if "own_lags" in g:
                r["skill_vs_own"] = 1 - rmse(ga, g[m].to_numpy(float)) / rmse(ga, g["own_lags"].to_numpy(float))
            yr.append(r)
    return Result(name=name, h=h, predictions=P, metrics=metrics, by_year=pd.DataFrame(yr),
                  coefs={m: pd.DataFrame(v) for m, v in coefs.items() if v})


def summary(results: list[Result]) -> pd.DataFrame:
    """One row per target x horizon x model."""
    out = []
    for r in results:
        m = r.metrics.reset_index()
        m.insert(0, "h", r.h)
        m.insert(0, "target", r.name)
        out.append(m)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()
