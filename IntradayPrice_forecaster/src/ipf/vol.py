"""Volatility forecasting: realised volatility over the next h minutes.

Target  RV(t, h) = sqrt( sum_{j=1..h/b} d_j^2 ), where d_j are one-bar changes of
        the instrument on the contracts held at t. The window must lie in one core
        session, like the return targets. It is modelled in logs, with a floor of
        half a tick.
Benchmarks
        rw    trailing RV over the previous h (the random walk for volatility)
        tod   trailing 5-day RV per bar x the hourly volatility profile (training data only)
Models  har       OLS of log RV on log trailing RV (h, 1 day, 5 days) + hour dummies
                  + event flags (EIA/API release in the window, settlement window)
        lgbm      LightGBM on HAR inputs + base + "dist" features
        lgbm_pool one LightGBM across all instruments (instrument id as a category)
        fm_<m>    foundation-model quantile width (zero-shot), and fm_<m>_cal, the
                  same calibrated by OLS on the training window
Metrics vs each benchmark: R^2 on log RV (1 - SSE / SSE_bench), the QLIKE ratio,
        and the daily-clustered DM test on squared log errors.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ipf import config, instruments as I, targets
from ipf.data.panel import Panel
from ipf.evaluation import metrics, splits
from ipf.features import build, extra

TICKS = {"TTF": 0.005, "HH": 0.001, "Brent": 0.01}


def one_bar_changes_fixed(P: Panel, ins: I.Instrument, origin: np.ndarray, rows: np.ndarray) -> np.ndarray:
    prev = np.where(rows >= 0, rows - 1, -1)
    return ins.value_at(P, rows, origin) - ins.value_at(P, prev, origin)


def floor_of(P: Panel, ins: I.Instrument) -> np.ndarray:
    c, s = ins.legs[0]
    tick = TICKS[c]
    if ins.kind == "outright":
        return 0.5 * tick / P.comms[c].price[:, s]
    if ins.kind == "calendar":
        return np.full(P.T, 0.5 * tick)
    return np.full(P.T, 1e-5)


def rv_target(P: Panel, ins: I.Instrument, h: int) -> np.ndarray:
    """Forward RV over (t, t+h]; NaN unless the window is complete and inside one session."""
    nb = h // P.bar_min
    origin = np.arange(P.T)
    ss = np.zeros(P.T)
    ok = targets.origin_mask(P, ins).copy()
    core = ins.in_core(P)
    td = P.comms[ins.legs[0][0]].trade_date
    for j in range(1, nb + 1):
        rj = P.shift_rows(j * P.bar_min)
        valid = rj >= 0
        r = np.where(valid, rj, 0)
        # consecutive bars on the clock: row j-1 must be the previous bar of row j
        rprev = P.shift_rows((j - 1) * P.bar_min) if j > 1 else origin
        d = ins.value_at(P, rj, origin) - ins.value_at(P, rprev, origin)
        ok &= valid & (rprev >= 0) & core[r] & (td[r] == td) & np.isfinite(d)
        ss += np.nan_to_num(d) ** 2
    rv = np.sqrt(ss)
    rv = np.maximum(rv, floor_of(P, ins))
    return np.where(ok, rv, np.nan)


def rv_past(P: Panel, ins: I.Instrument, nbars: int) -> np.ndarray:
    """Trailing RV over the last ``nbars`` bars (fresh bars only, on held contracts)."""
    rows = np.arange(P.T)
    prev = build.asof_rows(P, P.bar_min)
    d = ins.value_at(P, rows, rows) - ins.value_at(P, prev, rows)
    d2 = pd.Series(np.where(ins.fresh(P) & ins.in_core(P), d, np.nan) ** 2)
    # Roll over traded core bars, not clock rows (sessions differ in length).
    obs = d2.dropna()
    m = obs.rolling(nbars, min_periods=max(2, nbars // 2)).mean().reindex(d2.index).ffill()
    return np.sqrt(m.to_numpy() * nbars)


def bars_per_session(P: Panel, ins: I.Instrument) -> int:
    core = ins.in_core(P)
    td = pd.Series(P.comms[ins.legs[0][0]].trade_date[core])
    return int(td.value_counts().median())


def har_frame(P: Panel, ins: I.Instrument, h: int) -> pd.DataFrame:
    nb = max(h // P.bar_min, 1)
    n_day = bars_per_session(P, ins)
    fl = floor_of(P, ins)
    f = {}
    for tag, n in (("h", nb), ("2h", 2 * nb), ("d", n_day), ("w", 5 * n_day)):
        f[f"lrv_{tag}"] = np.log(np.maximum(rv_past(P, ins, n) * np.sqrt(nb / n), fl))
    cal = build.calendar_features(P, ins)
    loc = P.index.tz_convert(P.comms[ins.legs[0][0]].tz)
    for hr in range(24):
        f[f"hr_{hr}"] = (loc.hour == hr).astype(float)
    # Scheduled event inside the forecast window.
    for name in ("eia_gas", "eia_oil", "api_oil"):
        to = cal[f"to_{name}"].to_numpy()
        f[f"evt_{name}"] = ((to > -h) & (to <= 0) & (to != -240)).astype(float)
    for c in ins.commodities:
        m = cal[f"min_to_settle_{c}"].to_numpy()
        f[f"evt_settle_{c}"] = ((m >= 0) & (m < h)).astype(float)
    f["dow"] = cal["dow"].to_numpy()
    f["days_to_roll"] = cal["days_to_roll"].to_numpy()
    return pd.DataFrame(f, index=P.index)


class HAR:
    def fit(self, X, y):
        self.cols = [c for c in X.columns if X[c].std() > 0]
        Z = X[self.cols].fillna(X[self.cols].median()).to_numpy()
        Z = np.c_[np.ones(len(Z)), Z]
        self.med = X[self.cols].median()
        self.b = np.linalg.lstsq(Z.T @ Z + 1e-3 * np.eye(Z.shape[1]), Z.T @ y, rcond=None)[0]
        return self

    def predict(self, X):
        Z = X[self.cols].fillna(self.med).to_numpy()
        return np.c_[np.ones(len(Z)), Z] @ self.b


def qlike(rv: np.ndarray, pred_log: np.ndarray) -> np.ndarray:
    ratio = rv ** 2 / np.exp(2 * pred_log)
    return ratio - np.log(ratio) - 1


def evaluate(y_log: np.ndarray, pred: np.ndarray, bench: np.ndarray, day: np.ndarray) -> dict:
    m = np.isfinite(y_log) & np.isfinite(pred) & np.isfinite(bench)
    y, p, b, d = y_log[m], pred[m], bench[m], day[m]
    sse, sse_b = np.sum((y - p) ** 2), np.sum((y - b) ** 2)
    # DM on squared log errors: model vs bench (positive stat = model better)
    loss_diff = (y - b) ** 2 - (y - p) ** 2
    dd = pd.Series(loss_diff).groupby(d).sum().to_numpy()
    n = len(dd)
    if n > 10:
        x = dd - dd.mean()
        var = (np.mean(x * x) + np.mean(x[1:] * x[:-1])) / n
        stat = dd.mean() / np.sqrt(var) if var > 0 else np.nan
        from scipy import stats
        pval = 1 - stats.t.cdf(stat, df=n - 1)
    else:
        stat, pval = np.nan, np.nan
    rv = np.exp(y)
    return {"n": int(m.sum()), "r2_vs_bench": 1 - sse / sse_b, "r2_log": 1 - sse / np.sum((y - y.mean()) ** 2),
            "qlike_ratio": float(np.mean(qlike(rv, p)) / np.mean(qlike(rv, b))),
            "dm_stat": float(stat), "dm_p": float(pval), "corr": float(np.corrcoef(y, p)[0, 1])}


def run(pn: str, names: list[str] | None = None, horizons: list[int] | None = None,
        stage: str = "all", fm_models: tuple[str, ...] = ("timestral_209M", "chronos2")) -> tuple[pd.DataFrame, pd.DataFrame]:
    from ipf.search import panel
    from ipf.models import tabular
    from ipf.models import foundation as F
    P = panel(pn)
    names = names or [i.name for i in I.all_instruments()]
    horizons = horizons or {"p30": [60, 120, 240], "p10": [30, 60, 120]}[pn]
    se = pd.Timestamp(config.experiment_cfg()["search_end"][pn], tz="UTC")
    cross = build.cross_features(P)
    rows, preds_all = [], []
    for h in horizons:
        frames = {}
        for n in names:
            ins = I.get(n)
            y = np.log(rv_target(P, ins, h))
            H = har_frame(P, ins, h)
            Xb = build.build(P, ins, cross)
            Xd = extra.build_extra(P, ins, ["dist"])
            X = pd.concat([H, Xb, Xd], axis=1)
            X = X.loc[:, ~X.columns.duplicated()]
            fmx = {}
            for m in fm_models:
                if F.cache_path(pn, m, n).exists() and h <= max(config.experiment_cfg()["panels"][pn]["horizons_min"]):
                    fr = F.fm_frame(pn, m, n, P.bar_min, config.experiment_cfg()["panels"][pn]["horizons_min"])
                    if f"sd_h{h}" in fr:
                        fmx[m] = np.log(np.maximum(fr[f"sd_h{h}"].reindex(P.index).to_numpy(), floor_of(P, ins)))
            frames[n] = (y, H, X, fmx, ins)
        for f in splits.folds(P.index, pn, h, P.bar_min, holdout=(stage == "holdout"),
                              paper=(stage == "paper")):
            if stage == "search" and f.test_start >= se:
                continue
            if stage == "confirm" and f.test_start < se:
                continue
            pool_X, pool_y = [], []
            per = {}
            for k, (n, (y, H, X, fmx, ins)) in enumerate(frames.items()):
                ok = np.isfinite(y)
                tr, te = f.train & ok, f.test & ok
                if tr.sum() < 300 or te.sum() < 30:
                    continue
                # tod benchmark: 5-day trailing level x hourly profile from training data
                hr = P.index.tz_convert(P.comms[ins.legs[0][0]].tz).hour
                resid = y - H["lrv_w"].to_numpy()
                prof = pd.Series(resid[tr]).groupby(np.asarray(hr)[tr]).mean()
                tod_b = H["lrv_w"].to_numpy() + pd.Series(np.asarray(hr)).map(prof).fillna(0).to_numpy()
                rec = pd.DataFrame({"y": y[te], "rw": H["lrv_h"].to_numpy()[te], "tod": tod_b[te],
                                    "day": P.comms[ins.legs[0][0]].trade_date[te]}, index=P.index[te])
                rec["har"] = HAR().fit(H[tr], y[tr]).predict(H[te])
                rec["lgbm"] = tabular.LGBM(objective="l2", min_data_in_leaf=100).fit(X[tr], y[tr]).predict(X[te])
                for m, v in fmx.items():
                    rec[f"fm_{m}"] = v[te]
                    lh, lw = H["lrv_h"].to_numpy(), H["lrv_w"].to_numpy()
                    a = np.isfinite(v) & np.isfinite(lh) & np.isfinite(lw) & tr
                    if a.sum() > 100:
                        A = np.c_[np.ones(a.sum()), v[a], lh[a], lw[a]]
                        coef = np.linalg.lstsq(A, y[a], rcond=None)[0]
                        rec[f"fm_{m}_cal"] = np.c_[np.ones(te.sum()), v[te], lh[te], lw[te]] @ coef
                rec["fold"], rec["instrument"], rec["h"] = f.k, n, h
                per[n] = rec
                Xk = X.copy()
                Xk["inst"] = k
                pool_X.append(Xk[tr])
                pool_y.append(y[tr])
                per[n + "__Xte"] = Xk[te]
            if pool_X:
                Xtr = pd.concat(pool_X)
                ytr = np.concatenate(pool_y)
                o = np.argsort(Xtr.index.asi8, kind="stable")
                mdl = tabular.LGBM(objective="l2", min_data_in_leaf=200).fit(Xtr.iloc[o], ytr[o])
                for n in list(per):
                    if n.endswith("__Xte"):
                        continue
                    per[n]["lgbm_pool"] = mdl.predict(per[n + "__Xte"].reindex(columns=Xtr.columns))
            preds_all += [v for k_, v in per.items() if not k_.endswith("__Xte")]
    preds = pd.concat(preds_all)
    model_cols = [c for c in preds.columns if c not in ("y", "rw", "tod", "day", "fold", "instrument", "h")]
    for (n, h), g in preds.groupby(["instrument", "h"]):
        for m in model_cols + ["tod"]:
            for b in ("rw", "tod"):
                if m == b:
                    continue
                e = evaluate(g.y.to_numpy(), g[m].to_numpy(), g[b].to_numpy(), g.day.to_numpy())
                rows.append({"panel": pn, "instrument": n, "h": h, "model": m, "bench": b, **e})
    return pd.DataFrame(rows), preds
