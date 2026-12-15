"""Walk-forward run for the crude-differential family (DIFFS).

Run from the repo root:  python OilRouteModel/scripts/run_diffs.py

Settings are fixed before the walk:
  * ridge alpha and per-family PCA ridge alpha: chosen by 4-block purged CV on the first
    504 origins (the first training window) of each target x horizon x family. Never on the test.
  * LightGBM: fixed a priori (shallow, regularised). Not tuned.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]          # BGN_LNG repo root
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from lightgbm import LGBMRegressor  # noqa: E402
from sklearn.base import BaseEstimator  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.linear_model import Ridge  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from OilRouteModel import bench as B  # noqa: E402
from OilRouteModel import features_diffs as FD  # noqa: E402

OUT = ROOT / "OilRouteModel" / "output"
OUT.mkdir(parents=True, exist_ok=True)
HORIZONS = (5, 10, 21)
ALPHAS = (1.0, 10.0, 100.0, 1000.0, 10000.0)
N_OWN = 4  # own_d1, own_d5, own_d21, own_gap63


def origins_for(y: pd.Series, X: pd.DataFrame | None, h: int, fwd: pd.Series | None) -> pd.DatetimeIndex:
    """Same origin rule as bench.run (kept here so the alpha step sees the same rows)."""
    yt = B.target(y, h, "diff")
    own = B.own_lag_features(y, "diff")
    feats = (own if X is None else X.join(own, how="left")).replace([np.inf, -np.inf], np.nan)
    ok = yt.notna() & feats.notna().all(axis=1)
    if fwd is not None:
        ok &= fwd.reindex(yt.index).notna()
    return yt.index[ok.reindex(yt.index).fillna(False).to_numpy()]


def design(y: pd.Series, X: pd.DataFrame | None, h: int, fwd: pd.Series | None):
    yt = B.target(y, h, "diff")
    own = B.own_lag_features(y, "diff")
    feats = (own if X is None else X.join(own, how="left")).replace([np.inf, -np.inf], np.nan)
    o = origins_for(y, X, h, fwd)
    return feats.loc[o], yt.loc[o]


def pick_alpha(make, Xo: pd.DataFrame, yo: pd.Series, h: int, n_train: int = B.MIN_TRAIN) -> float:
    """Blocked CV on the first training window only. Purge and embargo as in the bench."""
    X0 = Xo.iloc[:n_train].to_numpy(float)
    y0 = yo.iloc[:n_train].to_numpy(float)
    gap = h + B.EMBARGO
    blocks = np.array_split(np.arange(n_train), 4)
    score = {a: [] for a in ALPHAS}
    for blk in blocks:
        lo, hi = blk[0], blk[-1]
        tr = np.concatenate([np.arange(0, max(lo - gap, 0)), np.arange(min(hi + gap + 1, n_train), n_train)])
        if len(tr) < 100:
            continue
        for a in ALPHAS:
            est = make(a).fit(X0[tr], y0[tr])
            score[a].append(float(np.mean((y0[blk] - est.predict(X0[blk])) ** 2)))
    return min(ALPHAS, key=lambda a: np.mean(score[a]) if score[a] else np.inf)


class _Opaque(BaseEstimator):
    """Ridge behind a wrapper with no coef_, so bench.run does not try to pair the 6 PCA-ridge
    coefficients with the k raw column names (bench records coefs by raw column name)."""

    def __init__(self, alpha: float):
        self.alpha = alpha

    def fit(self, X, y):
        self.m_ = Ridge(alpha=self.alpha).fit(X, y)
        return self

    def predict(self, X):
        return self.m_.predict(X)


def pca_ridge(k: int, alpha: float):
    """Two PCs of the family (fitted inside each training window), own lags passed through scaled."""
    ct = ColumnTransformer([
        ("pca", make_pipeline(StandardScaler(), PCA(n_components=2)), list(range(k))),
        ("own", StandardScaler(), list(range(k, k + N_OWN))),
    ])
    return make_pipeline(ct, _Opaque(alpha))


def own_only_ridge(k: int, alpha: float):
    """Control: the target's own lags only, same CV-chosen shrinkage as the family models."""
    ct = ColumnTransformer([("own", StandardScaler(), list(range(k, k + N_OWN)))])
    return make_pipeline(ct, _Opaque(alpha))


def lgbm():
    return LGBMRegressor(n_estimators=200, learning_rate=0.03, max_depth=2, num_leaves=3,
                         min_child_samples=60, subsample=0.7, subsample_freq=1,
                         colsample_bytree=0.7, reg_lambda=5.0, random_state=0, verbose=-1)


def half_life(s: pd.Series) -> float:
    """AR(1) on daily levels: y_t = a + phi * y_{t-1}. Descriptive only."""
    d = pd.concat([s, s.shift(1)], axis=1, keys=["y", "x"]).dropna()
    X = np.column_stack([np.ones(len(d)), d["x"].to_numpy(float)])
    coef = np.linalg.lstsq(X, d["y"].to_numpy(float), rcond=None)[0]
    phi = coef[1]
    return float(-np.log(2) / np.log(phi)) if 0 < phi < 1 else float("nan")


def main() -> None:
    P = FD.load_daily()
    F = FD.build_families()
    T = FD.composites(P)
    long_X = pd.concat([F[k] for k in FD.LONG_FAMILIES], axis=1)
    rows, year_rows = [], []
    n_tests = 0

    for tname, y in T.items():
        y = y.rename(tname)
        for h in HORIZONS:
            fwd = None
            if tname == "dubai_efs_m2":
                fwd = (h / 21.0) * (P["px_efs_swap_m3"] - P["px_efs_swap_m2"])
            for fam, X in F.items():
                Xo, yo = design(y, X, h, fwd)
                k = X.shape[1]
                if len(yo) <= B.MIN_TRAIN + h + B.EMBARGO:
                    rows.append({"target": tname, "h": h, "family": fam, "model": "NOT_FITTED",
                                 "n_origins": len(yo)})
                    continue
                a_r = pick_alpha(lambda a: B.ridge(a)(), Xo, yo, h)
                a_p = pick_alpha(lambda a: pca_ridge(k, a), Xo, yo, h)
                a_o = pick_alpha(lambda a: own_only_ridge(k, a), Xo, yo, h)
                res = B.run(y, h, X, models={"ridge": B.ridge(a_r), "pca2": (lambda a=a_p: pca_ridge(k, a)),
                                             "own_cv": (lambda a=a_o: own_only_ridge(k, a))},
                            forward=fwd, name=tname)
                meta = {"target": tname, "h": h, "family": fam, "n_origins_all": len(yo),
                        "origin_start": str(res.predictions.index.min().date()),
                        "origin_end": str(res.predictions.index.max().date())}
                for m in res.metrics.index:
                    r = {**meta, "model": m, "alpha": {"ridge": a_r, "pca2": a_p, "own_cv": a_o}.get(m, np.nan),
                         "row_type": "metrics", **res.metrics.loc[m].to_dict()}
                    rows.append(r)
                    if m in ("ridge", "pca2", "own_cv"):
                        n_tests += 1
                for _, yr in res.by_year.iterrows():
                    year_rows.append({**meta, "row_type": "by_year", **yr.to_dict()})

            # combined long-history set: ridge and shallow LightGBM (fixed settings)
            Xo, yo = design(y, long_X, h, fwd)
            if len(yo) > B.MIN_TRAIN + h + B.EMBARGO:
                a_all = pick_alpha(lambda a: B.ridge(a)(), Xo, yo, h)
                ka = long_X.shape[1]
                a_oa = pick_alpha(lambda a: own_only_ridge(ka, a), Xo, yo, h)
                res = B.run(y, h, long_X, models={"ridge_all": B.ridge(a_all), "lgbm_all": lgbm,
                                                  "own_cv": (lambda a=a_oa: own_only_ridge(ka, a))},
                            forward=fwd, name=tname)
                meta = {"target": tname, "h": h, "family": "all_long", "n_origins_all": len(yo),
                        "origin_start": str(res.predictions.index.min().date()),
                        "origin_end": str(res.predictions.index.max().date())}
                for m in res.metrics.index:
                    rows.append({**meta, "model": m, "alpha": {"ridge_all": a_all, "own_cv": a_oa}.get(m, np.nan),
                                 "row_type": "metrics", **res.metrics.loc[m].to_dict()})
                    if m in ("ridge_all", "lgbm_all", "own_cv"):
                        n_tests += 1
                for _, yr in res.by_year.iterrows():
                    year_rows.append({**meta, "row_type": "by_year", **yr.to_dict()})

    # half-lives of mean reversion on daily levels (descriptive)
    hl_rows = []
    for tname, y in T.items():
        s_full = y.loc[:CUTOFF_TS]
        s_3y = s_full.loc[s_full.index >= CUTOFF_TS - pd.DateOffset(years=3)]
        hl_rows.append({"row_type": "half_life", "target": tname,
                        "half_life_bd_full": half_life(s_full),
                        "half_life_bd_last3y": half_life(s_3y),
                        "n_full": int(s_full.dropna().shape[0]), "n_last3y": int(s_3y.dropna().shape[0])})

    out = pd.concat([pd.DataFrame(rows), pd.DataFrame(year_rows), pd.DataFrame(hl_rows)], ignore_index=True)
    out = out.round(6)
    out.to_csv(OUT / "diffs_results.csv", index=False)
    print(f"model comparisons vs own_lags (non-benchmark models, target x h x family): {n_tests}")
    print(out.loc[out.row_type == "metrics", ["target", "h", "family", "model", "n", "skill_vs_own_lags",
                                             "skill_vs_rw", "dm_p_vs_own", "hit_rate", "ic"]]
          .sort_values("skill_vs_own_lags", ascending=False).head(40).to_string())
    print(out.loc[out.row_type == "half_life"].to_string())


CUTOFF_TS = FD.CUTOFF

if __name__ == "__main__":
    main()
