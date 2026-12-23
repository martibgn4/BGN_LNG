"""Feature / model / hyperparameter search under the search-confirm protocol (D-009).

A *spec* is a dict:
    name      unique label
    features  list of families: "base" (features/build.py) plus any of extra.FAMILIES
    model     tabular model name (models/tabular.py REGISTRY)
    params    model kwargs
    pool      None (one model per instrument), "kind" (one per outright / calendar /
              ratio group, with an instrument id) or "all"
    window    None (expanding) or training window in days (rolling)

``run_spec(..., stage="search")`` fits and scores on test folds that start
before ``search_end``; ``stage="confirm"`` on folds from ``search_end`` to the
holdout. Every call appends one row per instrument x horizon x label to
output/search/trials.csv, so the number of trials is always known.
"""
from __future__ import annotations

import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from ipf import config, instruments as I
from ipf.data.panel import Panel, build_panel
from ipf.evaluation import metrics, splits
from ipf.features import build, extra
from ipf.models import tabular
from ipf.pipeline import origin_frame

_P: dict[str, Panel] = {}
_X: dict[tuple, pd.DataFrame] = {}
_OF: dict[tuple, pd.DataFrame] = {}


def panel(name: str) -> Panel:
    if name not in _P:
        _P[name] = build_panel(name)
    return _P[name]


def features(pn: str, ins_name: str, fams: tuple[str, ...]) -> pd.DataFrame:
    key = (pn, ins_name, fams)
    if key not in _X:
        P = panel(pn)
        ins = I.get(ins_name)
        parts = []
        if "base" in fams:
            ck = (pn, "__cross__", ())
            if ck not in _X:
                _X[ck] = build.cross_features(P)
            parts.append(build.build(P, ins, _X[ck]))
        rest = [f for f in fams if f != "base"]
        if rest:
            parts.append(extra.build_extra(P, ins, rest))
        X = pd.concat(parts, axis=1)
        _X[key] = X.loc[:, ~X.columns.duplicated()]
    return _X[key]


def oframe(pn: str, ins_name: str, h: int, label: str) -> pd.DataFrame:
    key = (pn, ins_name, h, label)
    if key not in _OF:
        _OF[key] = origin_frame(panel(pn), I.get(ins_name), h, label)
    return _OF[key]


def stage_folds(pn: str, h: int, stage: str):
    P = panel(pn)
    se = pd.Timestamp(config.experiment_cfg()["search_end"][pn], tz="UTC")
    fs = splits.folds(P.index, pn, h, P.bar_min)
    return [f for f in fs if (f.test_start < se) == (stage == "search")]


def spec_id(spec: dict) -> str:
    return hashlib.md5(json.dumps(spec, sort_keys=True, default=str).encode()).hexdigest()[:10]


def _fit_predict(spec, Xtr, ytr, Xte):
    mdl = tabular.make(spec["model"], **spec.get("params", {}))
    if spec["model"] != "lgbm" and "inst" in Xtr.columns:
        Xtr, Xte = Xtr.drop(columns="inst"), Xte.drop(columns="inst")
    return mdl.fit(Xtr, ytr).predict(Xte)


def _train_mask(P: Panel, f, window):
    m = f.train.copy()
    if window:
        m &= np.asarray(P.index >= f.test_start - pd.Timedelta(days=window))
    return m


def predict_group(pn: str, spec: dict, names: list[str], h: int, label: str, stage: str) -> dict[str, pd.DataFrame]:
    """Predictions for a group of instruments (pooled when spec['pool'])."""
    P = panel(pn)
    fams = tuple(spec["features"])
    data = {}
    for k, n in enumerate(names):
        X = features(pn, n, fams).copy()
        X["inst"] = k
        data[n] = (X, oframe(pn, n, h, label))
    out = {n: [] for n in names}
    for f in stage_folds(pn, h, stage):
        trm = _train_mask(P, f, spec.get("window"))
        if spec.get("pool"):
            Xs, ys = [], []
            for n, (X, of) in data.items():
                tr = trm & of.ok.to_numpy()
                Xs.append(X[tr])
                ys.append((of.y / of.scale).to_numpy()[tr])
            Xtr = pd.concat(Xs)
            ytr = np.concatenate(ys)
            order = np.argsort(Xtr.index.asi8, kind="stable")   # time order for the validation tail
            Xtr, ytr = Xtr.iloc[order], ytr[order]
            if len(ytr) < 500:
                continue
            Xte_all = []
            for n, (X, of) in data.items():
                te = f.test & of.ok.to_numpy()
                Xte_all.append((n, X[te], of[te]))
            Xte = pd.concat([x for _, x, _ in Xte_all])
            if not len(Xte):
                continue
            pred = _fit_predict(spec, Xtr, ytr, Xte)
            i = 0
            for n, x, of_te in Xte_all:
                rec = of_te[["y", "scale", "cost", "day", "step"]].copy()
                rec["fold"] = f.k
                rec["pred"] = pred[i:i + len(x)] * of_te.scale.to_numpy()
                i += len(x)
                out[n].append(rec)
        else:
            for n, (X, of) in data.items():
                tr = trm & of.ok.to_numpy()
                te = f.test & of.ok.to_numpy()
                if tr.sum() < 500 or te.sum() < 50:
                    continue
                ys = (of.y / of.scale).to_numpy()
                rec = of.loc[te, ["y", "scale", "cost", "day", "step"]].copy()
                rec["fold"] = f.k
                rec["pred"] = _fit_predict(spec, X.drop(columns="inst")[tr], ys[tr],
                                           X.drop(columns="inst")[te]) * of.scale.to_numpy()[te]
                out[n].append(rec)
    return {n: pd.concat(v) for n, v in out.items() if v}


def top_decile(df: pd.DataFrame, h: int, bar: int, q: float = 0.9) -> dict:
    """Trade only when |pred| exceeds the trailing 90th percentile of past |pred|
    (causal), on non-overlapping origins. P&L net of cost, in units of the
    target's scale (vol-normalised), with a day-clustered t-stat."""
    d = df.sort_index()
    a = d.pred.abs()
    thr = a.rolling(500, min_periods=100).quantile(q).shift(1)
    nb = max(h // bar, 1)
    sel = (a > thr) & ((d.step % nb) == 0)
    if sel.sum() < 20:
        return {"top_n": int(sel.sum())}
    pnl = (np.sign(d.pred) * d.y - d.cost)[sel] / d.scale[sel]
    gross = (np.sign(d.pred) * d.y)[sel] / d.scale[sel]
    daily = pnl.groupby(d.day[sel].to_numpy()).sum()
    t = daily.mean() / daily.std() * np.sqrt(len(daily)) if daily.std() > 0 else np.nan
    return {"top_n": int(sel.sum()), "top_gross_sd": float(gross.mean()), "top_net_sd": float(pnl.mean()),
            "top_hit": float((np.sign(d.pred) == np.sign(d.y))[sel].mean()), "top_t": float(t)}


def score(df: pd.DataFrame, h: int, bar: int) -> dict:
    s = metrics.summarise(df.y.to_numpy(), df.pred.to_numpy(), df.day.to_numpy(), df.fold.to_numpy())
    st = metrics.strategy(df.y.to_numpy(), df.pred.to_numpy(), df.day.to_numpy(), df.step.to_numpy(),
                          max(h // bar, 1), df.cost.to_numpy())
    return {**s, **st, **top_decile(df, h, bar)}


def _job(args):
    pn, spec, names, h, label, stage = args
    t0 = time.time()
    preds = predict_group(pn, spec, names, h, label, stage)
    bar = panel(pn).bar_min
    rows = []
    for n, df in preds.items():
        rows.append({"panel": pn, "spec": spec["name"], "spec_id": spec_id(spec), "stage": stage,
                     "instrument": n, "h": h, "label": label, **score(df, h, bar),
                     "secs": time.time() - t0})
    return rows, preds


def groups(names: list[str], pool) -> list[list[str]]:
    if pool == "all":
        return [names]
    if pool == "kind":
        by = {}
        for n in names:
            by.setdefault(I.get(n).kind, []).append(n)
        return list(by.values())
    return [[n] for n in names]


def run_spec(pn: str, spec: dict, names: list[str] | None = None, horizons: list[int] | None = None,
             labels: tuple[str, ...] = ("exec",), stage: str = "search", workers: int = 6,
             save_preds: bool = False) -> pd.DataFrame:
    names = names or [i.name for i in I.all_instruments()]
    horizons = horizons or config.experiment_cfg()["panels"][pn]["horizons_min"]
    jobs = [(pn, spec, g, h, lab, stage) for g in groups(names, spec.get("pool"))
            for h in horizons for lab in labels]
    rows = []
    pdir = config.output_dir() / "search" / "preds" / pn / spec["name"]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for (r, preds), job in zip(ex.map(_job, jobs), jobs):
            rows += r
            if save_preds:
                pdir.mkdir(parents=True, exist_ok=True)
                for n, df in preds.items():
                    df.to_parquet(pdir / f"{n}__h{job[3]}__{job[4]}__{stage}.parquet")
    out = pd.DataFrame(rows)
    out["spec_json"] = json.dumps(spec, sort_keys=True, default=str)
    # One file per trial run: appending to one CSV misaligns columns when the
    # metric set changes.
    d = config.output_dir() / "search" / "trials"
    d.mkdir(parents=True, exist_ok=True)
    out.to_csv(d / f"{pn}__{spec['name']}__{stage}__{spec_id(spec)}.csv", index=False)
    return out


def trials() -> pd.DataFrame:
    d = config.output_dir() / "search" / "trials"
    return pd.concat([pd.read_csv(f) for f in sorted(d.glob("*.csv"))], ignore_index=True)


def leaderboard(stage: str = "search", panel_: str | None = None) -> pd.DataFrame:
    t = trials()
    t = t[t.stage == stage]
    if panel_:
        t = t[t.panel == panel_]
    g = t.groupby(["panel", "spec"]).agg(
        cells=("oos_r2", "size"), mean_r2=("oos_r2", "mean"), median_r2=("oos_r2", "median"),
        frac_pos=("oos_r2", lambda x: (x > 0).mean()),
        n_sig=("dm_p", lambda x: (x < 0.05).sum()), mean_ic=("ic", "mean"),
        top_net=("top_net_sd", "mean"), top_t_pos=("top_t", lambda x: (x > 2).sum()))
    return g.sort_values("mean_r2", ascending=False).reset_index()
