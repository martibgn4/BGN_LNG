"""Walk-forward runner: every instrument x horizon x label x model, same folds.

Outputs (git-ignored, derived from licensed data):
  output/predictions/<panel>/<instrument>__h<h>__<label>.parquet
      one row per test origin: t, fold, day, step, y, scale, cost, <model columns>
  output/summary_<panel>[_holdout].csv   one row per instrument x h x label x model
"""
from __future__ import annotations

import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from ipf import config, instruments as I, targets
from ipf.data.panel import Panel, build_panel
from ipf.evaluation import metrics, splits
from ipf.features import build
from ipf.models import tabular


def pred_dir(panel: str, holdout: bool = False) -> Path:
    p = config.output_dir() / ("predictions_holdout" if holdout else "predictions") / panel
    p.mkdir(parents=True, exist_ok=True)
    return p


def origin_frame(P: Panel, ins: I.Instrument, h: int, label: str) -> pd.DataFrame:
    """Per-row target, vol scale, cost (in target units), day and step."""
    y = targets.target(P, ins, h, label)
    X_own = build.own_features(P, ins)
    h_bars = h // P.bar_min
    scale = X_own["rv_long"].to_numpy() * np.sqrt(h_bars)
    ok = targets.origin_mask(P, ins) & np.isfinite(y) & np.isfinite(scale) & (scale > 0)
    lead = P.comms[ins.legs[0][0]]
    first, _ = build._session_first_rows(P, ins)
    step = np.arange(P.T) - first
    costs = config.experiment_cfg()["costs_roundtrip"]
    if ins.kind == "outright":
        c, s = ins.legs[0]
        cost = costs[c] / P.comms[c].price[:, s]
    elif ins.kind == "calendar":
        cost = np.full(P.T, 2 * costs[ins.legs[0][0]])
    else:
        cost = np.full(P.T, costs["ratio_bps"] / 1e4)
    return pd.DataFrame({"y": y, "scale": scale, "cost": cost, "day": lead.trade_date,
                         "step": step, "ok": ok}, index=P.index)


def run_one(P: Panel, ins: I.Instrument, h: int, label: str, cross: pd.DataFrame,
            models: list[str] | None = None, holdout: bool = False) -> pd.DataFrame:
    X = build.build(P, ins, cross)
    of = origin_frame(P, ins, h, label)
    models = models or tabular.default_models(ins.kind)
    out = []
    for f in splits.folds(P.index, P.name, h, P.bar_min, holdout=holdout):
        tr = f.train & of.ok.to_numpy()
        te = f.test & of.ok.to_numpy()
        if not holdout:
            splits.assert_no_holdout(P.index, tr | te)
        if tr.sum() < 500 or te.sum() < 50:
            continue
        ys = (of.y / of.scale).to_numpy()
        rec = of.loc[te, ["y", "scale", "cost", "day", "step"]].copy()
        rec["fold"] = f.k
        for m in models:
            mdl = tabular.make(m).fit(X[tr], ys[tr])
            rec[m] = mdl.predict(X[te]) * of.scale.to_numpy()[te]
        if "ridge" in rec and "lgbm" in rec:
            rec["ens"] = 0.5 * (rec["ridge"] + rec["lgbm"])
        out.append(rec)
    return pd.concat(out) if out else pd.DataFrame()


def _worker(args):
    panel, name, horizons, labels, holdout = args
    P = build_panel(panel)
    cross = build.cross_features(P)
    ins = I.get(name)
    done = []
    for h in horizons:
        for label in labels:
            t0 = time.time()
            df = run_one(P, ins, h, label, cross, holdout=holdout)
            if len(df):
                df.index.name = "t"
                df.to_parquet(pred_dir(panel, holdout) / f"{name}__h{h}__{label}.parquet")
            done.append(f"{name} h{h} {label}: {len(df)} rows, {time.time() - t0:.0f}s")
    return done


def run_panel(panel: str, names: list[str] | None = None, holdout: bool = False,
              workers: int = 6) -> None:
    ex = config.experiment_cfg()
    horizons = ex["panels"][panel]["horizons_min"]
    labels = ex["labels"]
    names = names or [i.name for i in I.all_instruments()]
    build_panel(panel, use_cache=True)          # warm the parquet cache once
    jobs = [(panel, n, horizons, labels, holdout) for n in names]
    with ProcessPoolExecutor(max_workers=workers) as ex_:
        for lines in ex_.map(_worker, jobs):
            for line in lines:
                print(line, flush=True)


def summarise_panel(panel: str, holdout: bool = False) -> pd.DataFrame:
    rows = []
    gate = config.experiment_cfg()["pass_gate"]
    for path in sorted(pred_dir(panel, holdout).glob("*.parquet")):
        name, h, label = path.stem.split("__")
        h = int(h[1:])
        df = pd.read_parquet(path)
        P_bar = config.experiment_cfg()["panels"][panel]["bar_minutes"]
        model_cols = [c for c in df.columns if c not in ("y", "scale", "cost", "day", "step", "fold")]
        for m in model_cols:
            s = metrics.summarise(df.y.to_numpy(), df[m].to_numpy(), df.day.to_numpy(),
                                  df.fold.to_numpy())
            st = metrics.strategy(df.y.to_numpy(), df[m].to_numpy(), df.day.to_numpy(),
                                  df.step.to_numpy(), h // P_bar, df.cost.to_numpy())
            rows.append({"panel": panel, "instrument": name, "h": h, "label": label,
                         "model": m, **s, **st})
    out = pd.DataFrame(rows)
    if len(out):
        out["passes_label"] = ((out.oos_r2 > gate["oos_r2_min"]) & (out.dm_p < gate["hln_dm_p_max"])
                               & (out.pos_fold_frac >= gate["min_positive_folds_frac"]))
        both = out.pivot_table(index=["instrument", "h", "model"], columns="label",
                               values="passes_label", aggfunc="first")
        both = both.all(axis=1).rename("passes_gate")
        out = out.merge(both.reset_index(), on=["instrument", "h", "model"], how="left")
        suffix = "_holdout" if holdout else ""
        out.to_csv(config.output_dir() / f"summary_{panel}{suffix}.csv", index=False)
    return out
