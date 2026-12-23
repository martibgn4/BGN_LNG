"""Freight walk-forward: BDTI, TD7, TD3C, TD20 M1 log changes at 5/10/21 bd.

Run from the repo root:  python OilRouteModel/scripts/run_freight.py
Writes OilRouteModel/output/freight_results.csv (metrics for every model, overall and by year).
Every number comes from OilRouteModel/bench.py (run). Families are tested one at a time against
own_lags in the same walk; a PCA-all run (2 PCs per family) carries ridge and LightGBM.
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from OilRouteModel import bench as B  # noqa: E402
from OilRouteModel import features_freight as F  # noqa: E402

warnings.filterwarnings("ignore")
OUT = REPO / "OilRouteModel" / "output" / "freight_results.csv"
HORIZONS = (5, 10, 21)
GRID = (1.0, 10.0, 100.0, 1000.0)
ALPHA_LOG = []

TARGETS = {
    "bdti": dict(col="fr_bdti", route=None),
    "td7": dict(col="fr_td7_m1", route="td7"),
    "td3c": dict(col="fr_td3c_m1", route="td3c"),
    "td20": dict(col="fr_td20_m1", route="td20"),
}
CURVE_OTHER = {"bdti": "td7", "td7": "td20", "td3c": "td20", "td20": "td7"}


# --- estimators -------------------------------------------------------------------------------

class SelectRidge:
    """Ridge on a chosen subset of the columns the bench passes (family + own lags)."""

    def __init__(self, idx, alpha):
        self.idx, self.alpha = list(idx), alpha

    def fit(self, X, y):
        self.m_ = make_pipeline(StandardScaler(), Ridge(alpha=self.alpha)).fit(X[:, self.idx], y)
        return self

    def predict(self, X):
        return self.m_.predict(X[:, self.idx])


class PCAModel:
    """Per-family PCA (2 PCs, fitted on the training window only) plus own lags, then a head."""

    def __init__(self, groups, own_idx, head):
        self.groups, self.own_idx, self.head = groups, list(own_idx), head

    def _feat(self, X, fit):
        parts = []
        for k, g in enumerate(self.groups):
            Z = X[:, g]
            if fit:
                self.sc_[k] = StandardScaler().fit(Z)
                self.pc_[k] = PCA(n_components=2).fit(self.sc_[k].transform(Z))
            parts.append(self.pc_[k].transform(self.sc_[k].transform(Z)))
        parts.append(X[:, self.own_idx])
        return np.hstack(parts)

    def fit(self, X, y):
        self.sc_, self.pc_ = {}, {}
        self.head_ = self.head().fit(self._feat(X, True), y)
        return self

    def predict(self, X):
        return self.head_.predict(self._feat(X, False))


def ridge_head(alpha):
    return lambda: make_pipeline(StandardScaler(), Ridge(alpha=alpha))


def lgbm_head():
    return LGBMRegressor(num_leaves=7, min_child_samples=50, n_estimators=200,
                         learning_rate=0.03, subsample=0.8, subsample_freq=1,
                         colsample_bytree=0.8, reg_lambda=1.0, random_state=0,
                         verbose=-1, n_jobs=1)


# --- origins and alpha (first training window only) -------------------------------------------

def origins_of(y, h, X, forward):
    """Replicates bench.run's origin set so alpha is chosen on exactly the bench's first window."""
    yt = B.target(y, h, "log")
    own = B.own_lag_features(y, "log")
    feats = own if X is None else X.join(own, how="left")
    feats = feats.replace([np.inf, -np.inf], np.nan)
    ok = yt.notna() & feats.notna().all(axis=1)
    if forward is not None:
        ok &= forward.reindex(yt.index).notna()
    origins = yt.index[ok.reindex(yt.index).fillna(False).to_numpy()]
    return origins, yt


def choose_alpha(make, Xa, ya, h, tag):
    """Grid over alpha on the first MIN_TRAIN origins only: fit on the first 2/3, score the rest
    after the purge. Nothing after the first training window is looked at."""
    n0 = min(B.MIN_TRAIN, len(ya))
    X0, y0 = Xa[:n0], ya[:n0]
    cut = int(n0 * 2 / 3)
    gap = h + B.EMBARGO
    best = None
    for a in GRID:
        est = make(a).fit(X0[:cut], y0[:cut])
        e = B.rmse(y0[cut + gap:], est.predict(X0[cut + gap:]))
        if best is None or e < best[1]:
            best = (a, e)
    ALPHA_LOG.append((tag, h, best[0]))
    return best[0]


# --- one bench run ----------------------------------------------------------------------------

def run_models(name, y, h, Xfull, groups, models_builder, forward, mask_present):
    """Calls bench.run; returns (Result or None, status)."""
    try:
        r = B.run(y, h, Xfull, kind="log", models=models_builder(), forward=forward, name=name)
        return r, "ok"
    except ValueError as e:
        return None, f"infeasible: {str(e)[:120]}"


def assemble(fams: dict[str, pd.DataFrame]):
    """Concatenate families; returns X and per-family column positions."""
    X = pd.concat(fams.values(), axis=1)
    pos, i = {}, 0
    for k, v in fams.items():
        pos[k] = list(range(i, i + v.shape[1]))
        i += v.shape[1]
    return X, pos


def family_plan(target: str) -> tuple[dict[str, pd.DataFrame], list[str]]:
    """Feature families for one target, and the list used by the PCA-all run."""
    p, lf, cal = LOAD
    fam = FAM
    out: dict[str, pd.DataFrame] = {}
    route = TARGETS[target]["route"]
    own_key = target
    if route is not None:
        out["curve_own"] = fam[f"curve_{route}"]
    out["curve_other"] = fam[f"curve_{CURVE_OTHER[target]}"]
    early = [k for k in ("bdti", "bcti", "td7") if k != own_key]
    late = [k for k in ("td3c", "td20") if k != own_key]
    out["b_early"] = F.freight_family(p, cal, early)
    out["b_late"] = F.freight_family(p, cal, late)
    out["eq"] = fam["eq"]
    out["crude"] = fam["crude"]
    out["dubai"] = fam["dubai"]
    out["bunkers"] = fam["bunkers"]
    out["f_ow"] = fam["f_ow"]
    out["f_eia"] = fam["f_eia"]
    out["f_opec"] = fam["f_opec"]
    pca_set = ["curve_own", "b_early", "eq", "crude", "bunkers", "f_ow", "f_eia", "f_opec"]
    pca_set = [k for k in pca_set if k in out]
    if target == "td3c":   # own curve starts 2024-10; keep it out of the PCA-all sample
        pca_set = [k for k in pca_set if k != "curve_own"]
    return out, pca_set


def main() -> None:
    global LOAD, FAM
    p, lf, cal = F.load()
    LOAD = (p, lf, cal)
    FAM = F.build_families(p, lf, cal)
    rows, dm_log = [], []
    for target, spec in TARGETS.items():
        series = F.daily(p, spec["col"])
        y = series.copy()
        route = spec["route"]
        fams, pca_set = family_plan(target)
        for h in HORIZONS:
            fwd_full = F.forward_roll_down(p, route, h, cal) if route else None
            variants = {"base": None}
            if route is not None:
                events = F.roll_dates(p, route, cal)
                variants["rollA"] = F.window_mask(cal, events, h)
            for vname, mask in variants.items():
                # forward benchmark needs M1 and M2 history; fall back to no forward if absent
                fwd_use = fwd_full
                status_fwd = "forward ok"
                if fwd_full is not None:
                    try:
                        origins_of(y, h, None, fwd_full)
                        if len(origins_of(y, h, None, fwd_full)[0]) <= B.MIN_TRAIN + h + B.EMBARGO:
                            raise ValueError("short")
                    except ValueError:
                        fwd_use = None
                        status_fwd = "forward infeasible (M2 history), run without forward"
                # one run per family, each with own_lags in the same walk
                runs = []
                for fname, fdf in fams.items():
                    X = fdf.copy()
                    if mask is not None:
                        X["mask"] = mask
                    k = fdf.shape[1]
                    origins, _ = origins_of(y, h, X, fwd_use)
                    yt = B.target(y, h, "log").reindex(origins)
                    feats_sub = fdf.join(B.own_lag_features(y, "log"), how="left").loc[origins]
                    Xa = feats_sub.to_numpy(float)
                    ya = yt.to_numpy(float)
                    idx_sub = list(range(k + 4))
                    if len(ya) > B.MIN_TRAIN + h + B.EMBARGO:
                        alpha = choose_alpha(lambda a: SelectRidge(idx_sub, a), Xa, ya, h,
                                             f"{target}/{vname}/{fname}")
                    else:
                        alpha = float("nan")
                    idx_full = list(range(k)) + [X.shape[1] + j for j in range(4)]
                    models = {f"ridge_{fname}": (lambda idx=idx_full, a=alpha: SelectRidge(idx, a))}
                    r, st = run_models(target, y, h, X, None, lambda m=models: m, fwd_use, mask is not None)
                    runs.append((f"fam:{fname}", r, st, alpha, k))
                # PCA-all: ridge and LightGBM on 2 PCs per family plus own lags
                Xall, pos = assemble({n: fams[n] for n in pca_set})
                if mask is not None:
                    Xall["mask"] = mask
                origins, _ = origins_of(y, h, Xall, fwd_use)
                yt = B.target(y, h, "log").reindex(origins)
                Xsub, _ = assemble({n: fams[n] for n in pca_set})
                feats_sub = Xsub.join(B.own_lag_features(y, "log"), how="left").loc[origins]
                Xa = feats_sub.to_numpy(float)
                ya = yt.to_numpy(float)
                own_sub = [Xsub.shape[1] + j for j in range(4)]
                groups = [pos[n] for n in pca_set]
                if len(ya) > B.MIN_TRAIN + h + B.EMBARGO:
                    alpha = choose_alpha(lambda a: PCAModel(groups, own_sub, ridge_head(a)),
                                         Xa, ya, h, f"{target}/{vname}/pca")
                else:
                    alpha = float("nan")
                ncol = Xall.shape[1]
                own_full = [ncol + j for j in range(4)]
                pca_models = {
                    "pca_ridge": (lambda g=groups, o=own_full, a=alpha: PCAModel(g, o, ridge_head(a))),
                    "pca_lgbm": (lambda g=groups, o=own_full: PCAModel(g, o, lgbm_head)),
                }
                r, st = run_models(target, y, h, Xall, groups, lambda m=pca_models: m, fwd_use, mask is not None)
                runs.append(("pca_all", r, st, alpha, Xall.shape[1]))

                for run_name, r, st, alpha, k in runs:
                    if r is None:
                        rows.append(dict(variant=vname, target=target, h=h, run=run_name, model="-",
                                         scope="ALL", status=st, forward=status_fwd, alpha=alpha))
                        continue
                    m = r.metrics
                    n_all = int(m["n"].iloc[0])
                    span = (r.predictions.index.min().date(), r.predictions.index.max().date())
                    for model, rowm in m.iterrows():
                        rows.append(dict(
                            variant=vname, target=target, h=h, run=run_name, model=model,
                            scope="ALL", status=st, forward=status_fwd, alpha=alpha,
                            n=int(rowm["n"]), sample_start=span[0], sample_end=span[1],
                            rmse=rowm["rmse"], skill_vs_rw=rowm["skill_vs_rw"],
                            skill_vs_own_lags=rowm["skill_vs_own_lags"],
                            skill_vs_forward=rowm.get("skill_vs_forward", np.nan),
                            dm_p_vs_rw=rowm["dm_p_vs_rw"], dm_p_vs_own=rowm.get("dm_p_vs_own", np.nan),
                            dm_p_vs_fwd=rowm.get("dm_p_vs_fwd", np.nan),
                            hit_rate=rowm["hit_rate"], ic=rowm["ic"]))
                    for _, yr in r.by_year.iterrows():
                        rows.append(dict(
                            variant=vname, target=target, h=h, run=run_name, model=yr["model"],
                            scope=f"year_{int(yr['year'])}", status=st, forward=status_fwd,
                            alpha=alpha, n=int(yr["n"]),
                            skill_vs_rw=yr["skill_vs_rw"], skill_vs_own_lags=yr.get("skill_vs_own", np.nan)))
                print(f"done {target} h={h} {vname}: {len(runs)} runs; {status_fwd}", flush=True)

    res = pd.DataFrame(rows)
    res = res.round({c: 4 for c in ["rmse", "skill_vs_rw", "skill_vs_own_lags", "skill_vs_forward",
                                    "dm_p_vs_rw", "dm_p_vs_own", "dm_p_vs_fwd", "hit_rate", "ic",
                                    "alpha"] if c in res.columns})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(OUT, index=False)
    print("wrote", OUT, "rows", len(res))
    n_dm = res[(res.scope == "ALL") & res.dm_p_vs_own.notna()
               & ~res.model.isin(["own_lags", "rw", "forward", "forward_fit"])].shape[0]
    print("DM tests vs own_lags:", n_dm)


if __name__ == "__main__":
    main()
