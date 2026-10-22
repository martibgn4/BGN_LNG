"""Model search v2 (D-066): forecast combination, shrinkage, HAR plus fundamentals, large-move classification.

``run``     : C (har_ridge) and D (T9 classifiers) specs walked forward and stored under ``data/live/search/v2/``.
``freeze``  : every v2 choice from SEARCH-PERIOD rows only (top-10 lists, lambdas, top C/D specs) -> ``frozen.json``
              + SHA-256. Uses the v1 run (``search/v1``) for A and B.
``confirm`` : scores the 34 frozen items once on [SEARCH_END, holdout start); Holm across every test.
"""
from __future__ import annotations

import dataclasses
import hashlib
import itertools
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ttf_forecaster.evaluation.backtest import walk_forward
from ttf_forecaster.evaluation.splits import SplitConfig, make_splits
from ttf_forecaster.evaluation.statistical_tests import dm_from_loss_differential, qlike
from ttf_forecaster.logging_config import get_logger
from ttf_forecaster.models.interface import make_model
from ttf_forecaster.pipelines import model_search as v1
from ttf_forecaster.pipelines.real_h1 import load_live_bundle
from ttf_forecaster.pipelines.real_regimes import holm
from ttf_forecaster.pipelines.real_vol import _context
from ttf_forecaster.settings import PROJECT_ROOT, load_config
from ttf_forecaster.targets import futures_targets
from ttf_forecaster.targets.common import session_horizon

log = get_logger(__name__)
SEARCH_END = v1.SEARCH_END
TOP_N_COMBO = 10
C_SETS, C_SAMPLES = ["PX", "ALL"], ["long_exp", "short_exp"]
D_SETS, D_SAMPLES, D_MODELS = list(v1.FAMILY_SETS), ["long_exp", "short_exp"], ["threshold_logistic", "lightgbm_event"]
T9 = {"T9_h5": 5, "T9_h20": 20}


def _store() -> Path:
    return PROJECT_ROOT / load_config("pipeline")["real"]["store"]


# ---------------------------------------------------------------------------------------------- C and D runs
def run(*, n_jobs: int = 16, config_dir: str | None = None) -> Path:
    from joblib import Parallel, delayed  # noqa: PLC0415

    root = _store()
    out = root / "search" / "v2"
    (out / "specs").mkdir(parents=True, exist_ok=True)
    bundle = load_live_bundle(root)
    ev = load_config("pipeline", config_dir)["evaluation"]
    base_split = SplitConfig.from_config(load_config("backtests", config_dir))
    ctx = _context(bundle, "TTF", config_dir)
    x_master = v1.master_features(bundle, ctx, root, config_dir)
    tail_cfg = load_config("targets", config_dir)["targets"]["T9"]["tail"]  # k 1.5, EWMA span 60 (targets.yaml)
    frames = {f"T8_h{h}": (futures_targets.build_realised_vol(ctx, [h]), h, "vol") for h in (5, 20)}
    frames.update({name: (futures_targets.build_tail(ctx, [h], k=float(tail_cfg.get("k", 1.5)), mode="ewma",
                                                     ewma_span=int(tail_cfg.get("ewma_span", 60)),
                                                     ewma_min_periods=int(tail_cfg.get("ewma_min_periods", 20))),
                          h, "cls") for name, h in T9.items()})
    jobs, meta = [], {}
    for name, (frame, h_decl, kind) in frames.items():
        h = session_horizon(frame, declared=h_decl)
        samples = C_SAMPLES if kind == "vol" else D_SAMPLES
        for sample in samples:
            start, scheme = v1.SAMPLES[sample]
            t = frame.loc[(frame["origin_time"] >= pd.Timestamp(start, tz="UTC")) & frame["value"].notna()]
            if kind == "vol":
                t = t.loc[t["value"] > 0].copy()
                t["value"] = np.log(t["value"])
            t = t.reset_index(drop=True)
            o = pd.DatetimeIndex(t["origin_time"].unique())
            x_full = x_master.reindex(o)
            x_full.attrs = dict(x_master.attrs)
            folds = make_splits(t, horizon=h, cfg=dataclasses.replace(base_split, scheme=scheme),
                                valid_origins=x_full.index)
            first_test = folds[0].test_start
            sets = C_SETS if kind == "vol" else D_SETS
            models = ["har_ridge"] if kind == "vol" else D_MODELS
            for fs, m in itertools.product(sets, models):
                xs = v1._columns(x_full, [f for f in v1.FAMILY_SETS[fs] if f != "ar"], ev, first_test)
                sid = f"{name}|{fs}|{m}|{sample}"
                meta[sid] = {"id": sid, "target": name, "features": fs, "model": m, "sample": sample, "horizon": h,
                             "kind": kind, "n_features": xs.shape[1]}
                pfile = out / "specs" / f"{v1._fname(sid)}.parquet"
                if not pfile.exists():
                    jobs.append((sid, m, xs, t, folds, h, pfile))
            if kind == "cls":  # base-rate benchmark once per (target, sample)
                bfile = out / "specs" / f"{v1._fname(f'{name}|base_rate|{sample}')}.parquet"
                if not bfile.exists():
                    jobs.append((f"{name}|base_rate|{sample}", "base_rate", x_full.iloc[:, :1], t, folds, h, bfile))
    (out / "specs.json").write_text(json.dumps(meta, indent=1, default=str))

    def _factory(m: str, h: int) -> Any:
        if m == "har_ridge":
            return make_model("har_ridge", horizon=h, rv_columns=v1.VOL_COLS["har"])
        if m in ("threshold_logistic", "lightgbm_event"):
            return make_model(m, horizon=h, threshold=None)
        return make_model(m, horizon=h)

    def _one(sid: str, m: str, xs: pd.DataFrame, t: pd.DataFrame, folds: list, h: int, pfile: Path) -> str:
        try:
            r = walk_forward(lambda: _factory(m, h), xs, t, folds, {}, model_id=m, is_synthetic=False,
                             dropna_features=False)
            p = r.predictions.loc[r.predictions["model_id"] == m, ["origin_time", "fold_id", "prediction", "actual"]]
            p.to_parquet(pfile)
            return f"ok {sid}"
        except Exception as exc:
            pfile.with_suffix(".error.txt").write_text(f"{type(exc).__name__}: {exc}")
            return f"ERROR {sid}: {type(exc).__name__}: {exc}"

    for msg in Parallel(n_jobs=n_jobs, verbose=5)(delayed(_one)(*j) for j in jobs):
        if msg.startswith("ERROR"):
            log.warning(msg)
    return out


# ---------------------------------------------------------------------------------------------- shared scoring
def _bench(target: str, sample: str = "long_exp") -> pd.DataFrame:
    b = pd.read_parquet(_store() / "search" / "v1" / "benchmarks" / f"{v1._fname(target + '|' + sample)}.parquet")
    wide = b.pivot_table(index="origin_time", columns="model_id", values="prediction")
    return wide.join(b.drop_duplicates("origin_time").set_index("origin_time")[["actual", "fold_id"]])


def _v1_pred(spec_id: str) -> pd.Series:
    p = pd.read_parquet(_store() / "search" / "v1" / "specs" / f"{v1._fname(spec_id)}.parquet")
    return p.set_index("origin_time")["prediction"]


def _combo(ids: list[str], kind: str) -> pd.Series:
    """Row-wise mean of the specs' forecasts over the specs available at each origin (vol: geometric mean)."""
    f = pd.concat({i: _v1_pred(i) for i in ids}, axis=1)
    return np.exp(np.log(f).mean(axis=1, skipna=True)) if kind == "vol" else f.mean(axis=1, skipna=True)


def _frame(pred: pd.Series, target: str, sample: str = "long_exp") -> pd.DataFrame:
    """Benchmarks of ``sample`` (C specs use their own sample; mixed-sample combinations use long_exp)."""
    b = _bench(target, sample)
    return b.join(pred.rename("prediction"), how="inner").dropna(subset=["prediction", "actual"])


def _lambda(f: pd.DataFrame, kind: str) -> float:
    if kind == "vol":
        x, y = np.log(f["prediction"]) - np.log(f["har"]), np.log(f["actual"]) - np.log(f["har"])
    else:
        x, y = f["prediction"], f["actual"]
    den = float((x * x).sum())
    return float(np.clip((x * y).sum() / den, 0.0, 1.0)) if den > 0 else 0.0


def _shrink(f: pd.DataFrame, lam: float, kind: str) -> pd.DataFrame:
    g = f.copy()
    if kind == "vol":
        g["prediction"] = np.exp(np.log(g["har"]) + lam * (np.log(g["prediction"]) - np.log(g["har"])))
    else:
        g["prediction"] = lam * g["prediction"]
    return g


def _score_reg(f: pd.DataFrame, kind: str, h: int) -> dict[str, Any]:
    return v1._score(f.assign(fold_id=f["fold_id"]), "ret" if kind == "ret" else "vol", h)


def _brier_score(p: pd.DataFrame, bench: pd.Series, h: int) -> dict[str, Any]:
    lm, lb = (p["prediction"] - p["actual"]) ** 2, (bench - p["actual"]) ** 2
    folds = pd.DataFrame({"m": lm, "b": lb, "fold": p["fold_id"]}).groupby("fold").mean()
    return {"n": len(p), "metric": float(1 - lm.mean() / lb.mean()), "fold_win_share": float((folds["m"] < folds["b"]).mean()),
            "n_folds": int(len(folds)), "dm_p": dm_from_loss_differential((lm - lb).to_numpy(), h).p_value,
            "base_rate": float(p["actual"].mean())}


def _v2_pred(sid: str) -> pd.DataFrame:
    return pd.read_parquet(_store() / "search" / "v2" / "specs" / f"{v1._fname(sid)}.parquet").set_index("origin_time")


# ---------------------------------------------------------------------------------------------- freeze
def freeze() -> dict[str, Any]:
    """All v2 choices from search-period rows only; written with its SHA-256 before any confirmation row is read."""
    root = _store()
    ranking = pd.read_csv(root / "search" / "v1" / "ranking.csv")
    ok = ranking.loc[ranking["status"] == "ok"]
    frozen: dict[str, Any] = {"A1": {}, "A2": {}, "B_combo": {}, "B_best": {}, "C": {}, "D": {}}
    for t, (_, _, _, kind) in v1.TARGETS.items():
        g = ok.loc[ok["target"] == t].sort_values("metric", ascending=False)
        frozen["A1"][t] = g["id"].tolist()
        frozen["A2"][t] = g["id"].head(TOP_N_COMBO).tolist()
        f2 = _frame(_combo(frozen["A2"][t], kind), t)
        frozen["B_combo"][t] = _lambda(f2.loc[f2.index < SEARCH_END], kind)
        best = g["id"].iloc[0]
        fb = _frame(_v1_pred(best), t)
        frozen["B_best"][t] = {"id": best, "lambda": _lambda(fb.loc[fb.index < SEARCH_END], kind)}
    specs = json.loads((root / "search" / "v2" / "specs.json").read_text())
    rows = []
    for sid, s in specs.items():
        pf = root / "search" / "v2" / "specs" / f"{v1._fname(sid)}.parquet"
        if not pf.exists():
            rows.append({**s, "status": "error"})
            continue
        p = _v2_pred(sid)
        p = p.loc[p.index < SEARCH_END]
        if s["kind"] == "vol":
            f = _frame(np.exp(p["prediction"]), s["target"], s["sample"])
            sc = _score_reg(f.loc[f.index < SEARCH_END], "vol", int(s["horizon"]))
        else:
            br = _v2_pred(f"{s['target']}|base_rate|{s['sample']}")["prediction"].reindex(p.index)
            sc = _brier_score(p.assign(prediction=p["prediction"]), br, int(s["horizon"]))
        rows.append({**s, "status": "ok", **sc})
    r2 = pd.DataFrame(rows)
    r2.to_csv(root / "search" / "v2" / "ranking_v2.csv", index=False)
    ok2 = r2.loc[r2["status"] == "ok"]
    for t in ("T8_h5", "T8_h20"):
        frozen["C"][t] = ok2.loc[ok2["target"] == t].sort_values("metric", ascending=False)["id"].head(1).tolist()
    for t in T9:
        frozen["D"][t] = ok2.loc[ok2["target"] == t].sort_values("metric", ascending=False)["id"].head(2).tolist()
    blob = json.dumps(frozen, indent=1, sort_keys=True, default=float)
    (root / "search" / "v2" / "frozen.json").write_text(blob)
    (root / "search" / "v2" / "frozen.sha256").write_text(hashlib.sha256(blob.encode()).hexdigest())
    return frozen


# ---------------------------------------------------------------------------------------------- confirm
def confirm() -> pd.DataFrame:
    root = _store() / "search" / "v2"
    blob = (root / "frozen.json").read_text()
    if hashlib.sha256(blob.encode()).hexdigest() != (root / "frozen.sha256").read_text().strip():
        raise RuntimeError("frozen.json changed after it was frozen")
    fz = json.loads(blob)
    specs = json.loads((root / "specs.json").read_text())
    rows = []

    def conf(f: pd.DataFrame) -> pd.DataFrame:
        return f.loc[f.index >= SEARCH_END]

    for t, (_, _, h, kind) in v1.TARGETS.items():
        hh = int(json.loads((_store() / "search" / "v1" / "specs.json").read_text())[fz["A2"][t][0]]["horizon"])
        f1 = conf(_frame(_combo(fz["A1"][t], kind), t))
        rows.append({"item": "A1 mean of all specs", "target": t, "detail": f"{len(fz['A1'][t])} specs",
                     **_score_reg(f1, kind, hh)})
        f2 = _frame(_combo(fz["A2"][t], kind), t)
        rows.append({"item": "A2 mean of top 10", "target": t, "detail": "", **_score_reg(conf(f2), kind, hh)})
        lam = float(fz["B_combo"][t])
        rows.append({"item": "B shrunk top-10 mean", "target": t, "detail": f"lambda {lam:.3f}",
                     **_score_reg(conf(_shrink(f2, lam, kind)), kind, hh)})
        bb = fz["B_best"][t]
        fb = _frame(_v1_pred(bb["id"]), t)
        rows.append({"item": "B shrunk search-best spec", "target": t,
                     "detail": f"{bb['id']} lambda {float(bb['lambda']):.3f}",
                     **_score_reg(conf(_shrink(fb, float(bb["lambda"]), kind)), kind, hh)})
    for t, ids in fz["C"].items():
        for sid in ids:
            s = specs[sid]
            f = conf(_frame(np.exp(_v2_pred(sid)["prediction"]), t, s["sample"]))
            rows.append({"item": "C HAR + fundamentals", "target": t, "detail": sid, **_score_reg(f, "vol", int(s["horizon"]))})
    for t, ids in fz["D"].items():
        for sid in ids:
            s = specs[sid]
            p = conf(_v2_pred(sid))
            br = _v2_pred(f"{t}|base_rate|{s['sample']}")["prediction"].reindex(p.index)
            po = _v2_pred(f"{t}|P|threshold_logistic|{s['sample']}")["prediction"].reindex(p.index)
            rows.append({"item": "D large-move classifier vs base rate", "target": t, "detail": sid,
                         **_brier_score(p, br, int(s["horizon"]))})
            rows.append({"item": "D large-move classifier vs price-only logit", "target": t, "detail": sid,
                         **_brier_score(p, po, int(s["horizon"]))})
    c = pd.DataFrame(rows)
    c["holm_p"] = holm(c["dm_p"])
    c["confirmed"] = (c["holm_p"] < 0.05) & (c["metric"] > 0)
    c.to_csv(root / "confirmation_v2.csv", index=False)
    return c


def report(c: pd.DataFrame, frozen_sha: str, ranking_v2: pd.DataFrame) -> str:
    out = ["# Model search v2: combination, shrinkage, HAR + fundamentals, large-move classification", "",
           "> **REAL DATA — EXPLORATORY, NOT A TRADING RECOMMENDATION.** Protocol `docs/modelling_log.md` D-066. Every "
           f"choice was made on origins before 2024-01-01 and frozen (SHA-256 `{frozen_sha[:16]}…`) before the "
           "confirmation period 2024-01-01..2025-09-30 was scored once. Holdout (from 2025-10-01) not evaluated.", "",
           "Metric: OOS R2 vs zero (returns, spreads), QLIKE reduction vs HAR (vol), Brier skill vs the stated benchmark "
           "(large moves). Positive = better than the benchmark.", "",
           f"**Confirmed items: {int(c['confirmed'].sum())} of {len(c)}** (Holm across {int(c['dm_p'].notna().sum())} tests).", "",
           "| item | target | detail | n | metric | fold win share | HLN-DM p | Holm p | confirmed | metric vs best "
           "benchmark (best, p) |", "|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in c.iterrows():
        vb = ("—" if pd.isna(r.get("metric_vs_best")) else
              f"{r['metric_vs_best']:.4f} ({r['best_benchmark']}, {r['dm_p_vs_best']:.4f})")
        out.append(f"| {r['item']} | {r['target']} | {str(r['detail']).replace('|', ' · ')} | {r['n']} | "
                   f"{r['metric']:.4f} | {r['fold_win_share']:.2f} | {r['dm_p']:.4f} | {r['holm_p']:.4f} | "
                   f"{'YES' if r['confirmed'] else 'no'} | {vb} |")
    ok = ranking_v2.loc[ranking_v2["status"] == "ok"]
    out += ["", "## Search period (v2 specs C and D)", "", "| target | specs | share > 0 | median | best |", "|---|---|---|---|---|"]
    for t, g in ok.groupby("target"):
        out.append(f"| {t} | {len(g)} | {(g['metric'] > 0).mean():.2f} | {g['metric'].median():.4f} | {g['metric'].max():.4f} |")
    return "\n".join(out) + "\n"
