"""Tests with market-behaviour states (D-070): R2 conditional evaluation, R3 regime-aware search, R4 hot-ahead.

States come from ``data/live/regimes/behaviour_states.parquet`` (point-in-time filtered, ``models/behaviour_states``).
Search period / confirmation period as in D-064; holdout locked.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ttf_forecaster.models import behaviour_states as bs
from ttf_forecaster.pipelines import model_search as ms
from ttf_forecaster.pipelines.real_regimes import holm
from ttf_forecaster.settings import PROJECT_ROOT, load_config

MIN_N = 60
HOLDOUT = pd.Timestamp("2025-10-01", tz="Europe/Amsterdam").tz_convert("UTC")
REGIME_COLS = ["regime__p_chill", "regime__p_hot", "regime__days_in_state"]


def _root() -> Path:
    return PROJECT_ROOT / load_config("pipeline")["real"]["store"]


def states() -> pd.DataFrame:
    return pd.read_parquet(_root() / "regimes" / "behaviour_states.parquet")


def regime_features() -> pd.DataFrame:
    """Point-in-time regime columns for the feature matrix (filtered probabilities only)."""
    p = states()
    return pd.DataFrame({"regime__p_chill": p["p_chill"], "regime__p_hot": p["p_hot"],
                         "regime__days_in_state": p["days_in_state"].astype(float)}, index=p.index)


def _mean_of_all(run: Path, target: str) -> tuple[pd.Series, str, int]:
    specs = json.loads((run / "specs.json").read_text())
    ids = [i for i, s in specs.items() if s["target"] == target]
    kind = specs[ids[0]].get("kind") or ms.TARGETS[target][3]
    preds = pd.concat({i: pd.read_parquet(run / "specs" / f"{ms._fname(i)}.parquet").set_index("origin_time")["prediction"]
                       for i in ids}, axis=1)
    mean = np.exp(np.log(preds).mean(axis=1)) if kind == "vol" else preds.mean(axis=1)
    return mean, kind, int(specs[ids[0]]["horizon"])


def r2_conditional() -> pd.DataFrame:
    """Per state, on the confirmation period: the frozen top-1 spec and the mean of all specs of every v1/v3 target."""
    st = states()["state"]
    rows = []
    for run in (_root() / "search" / "v1", _root() / "search" / "v3"):
        top = json.loads((run / "top_specs.json").read_text())
        specs = json.loads((run / "specs.json").read_text())
        for target, ids in top.items():
            s = specs[ids[0]]
            kind = s.get("kind") or ms.TARGETS[target][3]
            f_top = ms._load(run, ids[0], target, s["sample"])
            mean, _, h = _mean_of_all(run, target)
            b = pd.read_parquet(run / "benchmarks" / f"{ms._fname(target + '|long_exp')}.parquet")
            wide = b.pivot_table(index="origin_time", columns="model_id", values="prediction")
            f_mean = wide.join(b.drop_duplicates("origin_time").set_index("origin_time")[["actual", "fold_id"]]) \
                .join(mean.rename("prediction"), how="inner").dropna(subset=["prediction", "actual"])
            for item, f in (("top-1 spec", f_top), ("mean of all specs", f_mean)):
                f = f.loc[(f.index >= ms.SEARCH_END) & (f.index < HOLDOUT)]
                lab = st.reindex(f.index)
                for code, name in enumerate(bs.STATES):
                    g = f.loc[lab == code]
                    row = {"target": target, "item": item, "state": name, "n": len(g), "spec": ids[0] if item == "top-1 spec" else ""}
                    if len(g) >= MIN_N:
                        row.update(ms._score(g, kind, int(s["horizon"])))
                    rows.append(row)
    t = pd.DataFrame(rows)
    t["holm_p"] = holm(t["dm_p"]) if "dm_p" in t else np.nan
    t["confirmed"] = (t["holm_p"] < 0.05) & (t["metric"] > 0)
    return t


R_SAMPLES = {"r_exp": ("2018-07-01", "expanding"), "r_roll3y": ("2018-07-01", "rolling")}
R_FAMILY_SETS = {"PX+R": [*ms.FAMILY_SETS["PX"], "regime"], "ALL+R": [*ms.FAMILY_SETS["ALL"], "regime"]}
R_RETURN_MODELS = ["ridge", "lightgbm", "lightgbm_deep"]
R_VOL_MODELS = ["ridge", "lightgbm"]
R3_TARGETS = {**ms.TARGETS, **ms.V3_TARGETS}


def r3_build(n_jobs: int = 18) -> Path:
    return ms.build(out=_root() / "search" / "v4_regime", targets=R3_TARGETS, extra_features=regime_features(),
                    family_sets=R_FAMILY_SETS, return_models=R_RETURN_MODELS, vol_models=R_VOL_MODELS,
                    samples=R_SAMPLES, n_jobs=n_jobs)


# ---------------------------------------------------------------------------------------------- R4 hot ahead
R4_H = (5, 10)
R4_SHARE = 0.6
R4_SETS = ("PX+R", "ALL+R")
R4_MODELS = ("threshold_logistic", "lightgbm_event")


def hot_ahead_targets(p: pd.DataFrame, h: int, share: float = R4_SHARE) -> pd.DataFrame:
    """TARGET_SCHEMA rows: 1[share of 'hot' (argmax filtered) sessions in t+1..t+h >= share]; known at t+h."""
    hot = (p["state"] == 2).astype(float).to_numpy()
    idx = p.index
    rows = []
    for i in range(len(idx) - h):
        rows.append({"origin_time": idx[i], "target_id": f"hot_ahead_{h}", "horizon": h,
                     "value": float(hot[i + 1:i + 1 + h].mean() >= share), "label_known_time": idx[i + h],
                     "contract_id": None, "construction": "behaviour_state", "quality_flag": "ok"})
    return pd.DataFrame(rows)


def markov_event_probability(p: pd.DataFrame, fits: dict[str, Any], h: int, share: float = R4_SHARE) -> pd.Series:
    """Exact HMM probability that >= share of the next h sessions are 'hot', from the filtered probabilities and the
    transition matrix of the fit in force (DP over (state, hot count)). Benchmark for R4."""
    need = int(np.ceil(share * h - 1e-9))
    out = pd.Series(np.nan, index=p.index)
    cols = [f"p_{s}" for s in bs.STATES]
    for fd, fit in fits.items():
        rows = p["fit_date"] == fd
        if not rows.any():
            continue
        a = fit.transmat
        for t, prob in zip(p.index[rows], p.loc[rows, cols].to_numpy()):
            dist = np.zeros((3, h + 1))
            dist[:, 0] = prob
            for _ in range(h):
                nxt = np.zeros_like(dist)
                for c in range(h + 1):
                    step = dist[:, c] @ a
                    nxt[:2, c] += step[:2]
                    if c + 1 <= h:
                        nxt[2, c + 1] += step[2]
                dist = nxt
            out.loc[t] = float(dist[:, need:].sum())
    return out


def r4_run(n_jobs: int = 8) -> Path:
    """Walk forward the R4 classifiers and the base rate; store predictions with the Markov benchmark."""
    from joblib import Parallel, delayed  # noqa: PLC0415

    from ttf_forecaster.evaluation.backtest import walk_forward  # noqa: PLC0415
    from ttf_forecaster.evaluation.splits import SplitConfig, make_splits  # noqa: PLC0415
    from ttf_forecaster.models.interface import make_model  # noqa: PLC0415

    root = _root()
    out = root / "search" / "v5_hot_ahead"
    (out / "specs").mkdir(parents=True, exist_ok=True)
    x = pd.read_parquet(root / "features" / "model_search_cache" / "features_b65b6dbb79a14910.parquet")
    x_grades = json.loads((root / "features" / "model_search_cache" / "features_b65b6dbb79a14910.json").read_text())
    p, fits = bs.pit_states(x)
    xr = x.join(regime_features().reindex(x.index))
    xr.attrs = {"pit_grade": {**x_grades, **{c: "A" for c in REGIME_COLS}}}
    ev = load_config("pipeline")["evaluation"]
    cfg = SplitConfig.from_config(load_config("backtests"))
    jobs, meta = [], {}
    for h in R4_H:
        t = hot_ahead_targets(p, h)
        t = t.loc[t["origin_time"] >= pd.Timestamp(R_SAMPLES["r_exp"][0], tz="UTC")].reset_index(drop=True)
        o = pd.DatetimeIndex(t["origin_time"])
        xf = xr.reindex(o)
        xf.attrs = dict(xr.attrs)
        folds = make_splits(t, horizon=h, cfg=cfg, valid_origins=xf.index)
        markov = markov_event_probability(p, fits, h).reindex(o)
        pd.DataFrame({"origin_time": o, "prediction": markov.to_numpy()}).to_parquet(out / f"markov_h{h}.parquet")
        for fs in R4_SETS:
            xs = ms._columns(xf, [f for f in R_FAMILY_SETS[fs] if f != "ar"], ev, folds[0].test_start)
            for m in R4_MODELS:
                sid = f"hot_ahead_{h}|{fs}|{m}|r_exp"
                meta[sid] = {"id": sid, "target": f"hot_ahead_{h}", "features": fs, "model": m, "horizon": h,
                             "n_features": xs.shape[1]}
                jobs.append((sid, m, xs, t, folds, h))
        jobs.append((f"hot_ahead_{h}|base_rate|r_exp", "base_rate", xf.iloc[:, :1], t, folds, h))
    (out / "specs.json").write_text(json.dumps(meta, indent=1, default=str))

    def _one(sid: str, m: str, xs: pd.DataFrame, t: pd.DataFrame, folds: list, h: int) -> str:
        try:
            fac = (lambda: make_model(m, horizon=h, threshold=None)) if m in R4_MODELS else (lambda: make_model(m, horizon=h))
            r = walk_forward(fac, xs, t, folds, {}, model_id=m, is_synthetic=False, dropna_features=False)
            r.predictions.loc[r.predictions["model_id"] == m, ["origin_time", "fold_id", "prediction", "actual"]] \
                .to_parquet(out / "specs" / f"{ms._fname(sid)}.parquet")
            return f"ok {sid}"
        except Exception as exc:
            (out / "specs" / f"{ms._fname(sid)}.error.txt").write_text(f"{type(exc).__name__}: {exc}")
            return f"ERROR {sid}: {exc}"

    for msg in Parallel(n_jobs=n_jobs, verbose=5)(delayed(_one)(*j) for j in jobs):
        print(msg)
    return out


def _brier(p: pd.DataFrame, bench: pd.Series, h: int) -> dict[str, Any]:
    from ttf_forecaster.evaluation.statistical_tests import dm_from_loss_differential  # noqa: PLC0415

    ok = p["prediction"].notna() & bench.notna() & p["actual"].notna()
    p, bench = p.loc[ok], bench.loc[ok]
    lm, lb = (p["prediction"] - p["actual"]) ** 2, (bench - p["actual"]) ** 2
    folds = pd.DataFrame({"m": lm, "b": lb, "f": p["fold_id"]}).groupby("f").mean()
    return {"n": int(ok.sum()), "brier_model": float(lm.mean()), "brier_bench": float(lb.mean()),
            "skill": float(1 - lm.mean() / lb.mean()), "fold_win_share": float((folds["m"] < folds["b"]).mean()),
            "dm_p": dm_from_loss_differential((lm - lb).to_numpy(), h).p_value, "event_rate": float(p["actual"].mean())}


def r4_freeze_confirm() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rank on the search period (Brier skill vs base rate), freeze top 1 per h (SHA-256), confirm vs base rate and
    the Markov benchmark; Holm across the confirmation tests."""
    out = _root() / "search" / "v5_hot_ahead"
    specs = json.loads((out / "specs.json").read_text())

    def load(sid: str) -> pd.DataFrame:
        return pd.read_parquet(out / "specs" / f"{ms._fname(sid)}.parquet").set_index("origin_time")

    rows = []
    for sid, s in specs.items():
        p = load(sid)
        br = load(f"{s['target']}|base_rate|r_exp")["prediction"].reindex(p.index)
        srch = p.index < ms.SEARCH_END
        rows.append({**s, **_brier(p.loc[srch], br.loc[srch], int(s["horizon"]))})
    rank = pd.DataFrame(rows)
    top = {t: g.sort_values("skill", ascending=False)["id"].iloc[0] for t, g in rank.groupby("target")}
    blob = json.dumps(top, indent=1, sort_keys=True)
    (out / "top_specs.json").write_text(blob)
    (out / "top_specs.sha256").write_text(hashlib.sha256(blob.encode()).hexdigest())
    conf = []
    for t, sid in json.loads((out / "top_specs.json").read_text()).items():
        h = int(specs[sid]["horizon"])
        p = load(sid)
        p = p.loc[(p.index >= ms.SEARCH_END) & (p.index < HOLDOUT)]
        br = load(f"{t}|base_rate|r_exp")["prediction"].reindex(p.index)
        mk = pd.read_parquet(out / f"markov_h{h}.parquet").set_index("origin_time")["prediction"].reindex(p.index)
        for bname, b in (("base rate", br), ("HMM Markov forecast", mk)):
            conf.append({"target": t, "spec": sid, "benchmark": bname, **_brier(p, b, h)})
    c = pd.DataFrame(conf)
    c["holm_p"] = holm(c["dm_p"])
    c["confirmed"] = (c["holm_p"] < 0.05) & (c["skill"] > 0)
    rank.to_csv(out / "ranking.csv", index=False)
    c.to_csv(out / "confirmation.csv", index=False)
    return rank, c
