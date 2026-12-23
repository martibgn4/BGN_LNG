"""Exploratory model search on the live store (D-064). Search period / confirmation period protocol.

1. ``build`` : one point-in-time feature matrix with every family (cached), targets, and per (target, sample) the
   benchmark forecasts. Every spec = (target, feature set, model, sample/window) is walked forward in parallel and its
   out-of-sample predictions on ALL outer folds are stored under ``data/live/search/<run>/``.
2. ``rank``  : reads ONLY outer-test origins before ``SEARCH_END`` and writes the ranking and the frozen top-k list
   (``top_specs.json`` + its SHA-256). It never reads confirmation rows.
3. ``confirm``: reads ``top_specs.json`` and scores those specs once on [SEARCH_END, holdout start).
The locked holdout is excluded by the splitter and never evaluated.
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
from ttf_forecaster.models.baselines import make_target_lags
from ttf_forecaster.models.interface import make_model
from ttf_forecaster.pipelines.real_h1 import load_live_bundle
from ttf_forecaster.pipelines.real_vol import _context, cached_features
from ttf_forecaster.pipelines.real_regimes import holm
from ttf_forecaster.pipelines.synthetic_e2e import _select_columns
from ttf_forecaster.settings import PROJECT_ROOT, load_config
from ttf_forecaster.targets import futures_targets
from ttf_forecaster.targets.common import session_horizon

log = get_logger(__name__)

SEARCH_END = pd.Timestamp("2024-01-01", tz="Europe/Amsterdam").tz_convert("UTC")
TOP_K = 3
FAMILY_SETS = {
    "P": ["price", "curve", "calendar", "ar"],
    "PX": ["price", "curve", "calendar", "ar", "cross_commodity"],
    "PXS": ["price", "curve", "calendar", "ar", "cross_commodity", "storage"],
    "ALL": ["price", "curve", "calendar", "ar", "cross_commodity", "storage", "flows", "lng", "power"],
}
SAMPLES = {"long_exp": ("2017-01-01", "expanding"), "long_roll3y": ("2017-01-01", "rolling"),
           "short_exp": ("2021-01-01", "expanding")}
LGB_VARIANTS = {
    "lightgbm": {},
    "lightgbm_shallow": {"num_leaves": 3, "max_depth": 2, "min_child_samples": 200},
    "lightgbm_deep": {"num_leaves": 15, "max_depth": 4, "min_child_samples": 50},
}
RETURN_MODELS = ["ridge", "lasso", "elasticnet", "ridge_family_pca", *LGB_VARIANTS]
VOL_MODELS = ["ridge", "lightgbm"]
TARGETS = {  # name -> (builder, kwargs, horizon, kind)
    "T3_h1": ("m1_logret", {}, 1, "ret"), "T3_h5": ("m1_logret", {}, 5, "ret"), "T3_h20": ("m1_logret", {}, 20, "ret"),
    "T7a_h5": ("spread_change", {"which": "m1m2"}, 5, "ret"), "T7a_h20": ("spread_change", {"which": "m1m2"}, 20, "ret"),
    "T8_h5": ("realised_vol", {}, 5, "vol"), "T8_h20": ("realised_vol", {}, 20, "vol"),
}
VOL_COLS = {"trailing": {5: "price__rvol_5d", 20: "price__rvol_20d"},
            "har": ["price__rvol_1d", "price__rvol_5d", "price__rvol_22d"]}
MASTER_SPEC = {"name": "model_search_master", "first_origin": "2017-01-01",
               "feature_params": {"price": {"vol_windows": [1, 5, 20, 22, 60]}},
               "evaluation": {"feature_families": ["price", "curve", "calendar", "cross_commodity", "storage",
                                                   "flows", "lng", "power"]}}


def _fname(spec_id: str) -> str:
    """Filename-safe form of a spec id ('|' is not allowed in Windows file names)."""
    return spec_id.replace("|", "__")


def spec_grid() -> list[dict[str, Any]]:
    out = []
    for t, (_, _, _, kind) in TARGETS.items():
        models = RETURN_MODELS if kind == "ret" else VOL_MODELS
        for fs, m, s in itertools.product(FAMILY_SETS, models, SAMPLES):
            out.append({"id": f"{t}|{fs}|{m}|{s}", "target": t, "features": fs, "model": m, "sample": s})
    return out


def _model(name: str, h: int) -> Any:
    if name in LGB_VARIANTS:
        return make_model("lightgbm", horizon=h, **LGB_VARIANTS[name])
    return make_model(name, horizon=h)


def _predict(spec: dict[str, Any], x: pd.DataFrame, targets: pd.DataFrame, folds: list, h: int,
             kind: str) -> pd.DataFrame:
    """One spec's out-of-sample predictions (origin_time, fold_id, prediction) on every outer fold."""
    t = targets
    if kind == "vol":
        t = targets.copy()
        t["value"] = np.log(t["value"])
    res = walk_forward(lambda: _model(spec["model"], h), x, t, folds, {}, model_id=spec["model"],
                       is_synthetic=False, dropna_features=False)
    p = res.predictions.loc[res.predictions["model_id"] == spec["model"], ["origin_time", "fold_id", "prediction"]]
    if kind == "vol":
        p = p.assign(prediction=np.exp(p["prediction"]))
    return p


def _columns(x_full: pd.DataFrame, families: list[str], ev: dict[str, Any], first_test: pd.Timestamp) -> pd.DataFrame:
    keep = [c for c in x_full.columns if c.split("__")[0] in families]
    sub = x_full[keep]
    sub.attrs = {"pit_grade": {c: g for c, g in x_full.attrs.get("pit_grade", {}).items() if c in keep}}
    return _select_columns(sub, ev, first_test)


def master_features(bundle: Any, ctx: Any, root: Path, config_dir: str | None = None) -> pd.DataFrame:
    """The cached all-family matrix on the union of every TARGETS origin from 2017 (same key -> same cache)."""
    first = pd.Timestamp(MASTER_SPEC["first_origin"], tz="UTC")
    origins = set()
    for builder, kw, h, _ in TARGETS.values():
        origins |= {o for o in getattr(futures_targets, f"build_{builder}")(ctx, [h], **kw)["origin_time"] if o >= first}
    return cached_features(bundle, MASTER_SPEC, pd.DatetimeIndex(sorted(origins)),
                           root / "features" / "model_search_cache", config_dir)


def build(*, out: Path | None = None, n_jobs: int = 16, only_targets: list[str] | None = None,
          config_dir: str | None = None, targets: dict[str, tuple] | None = None,
          extra_features: pd.DataFrame | None = None, family_sets: dict[str, list[str]] | None = None,
          return_models: list[str] | None = None, vol_models: list[str] | None = None,
          samples: dict[str, tuple[str, str]] | None = None) -> Path:
    """Run every spec of ``spec_grid`` (optionally a subset of targets); returns the run directory."""
    from joblib import Parallel, delayed  # noqa: PLC0415

    root = PROJECT_ROOT / load_config("pipeline", config_dir)["real"]["store"]
    out = out or root / "search" / "v1"
    out.mkdir(parents=True, exist_ok=True)
    bundle = load_live_bundle(root)
    ev = load_config("pipeline", config_dir)["evaluation"]
    base_split = SplitConfig.from_config(load_config("backtests", config_dir))
    ctx = _context(bundle, "TTF", config_dir)
    targets = targets or TARGETS
    tgt_frames = {}
    for name, (builder, kw, h, _) in targets.items():
        if only_targets and name not in only_targets:
            continue
        tgt_frames[name] = getattr(futures_targets, f"build_{builder}")(ctx, [h], **kw)
    x_master = master_features(bundle, ctx, root, config_dir)
    if extra_features is not None:  # e.g. point-in-time regime columns (D-070); grade A (derived from settlements)
        grades = {**x_master.attrs.get("pit_grade", {}), **{c: "A" for c in extra_features.columns}}
        x_master = x_master.join(extra_features.reindex(x_master.index))
        x_master.attrs = {"pit_grade": grades}
    family_sets = family_sets or FAMILY_SETS
    samples = samples or SAMPLES
    return_models, vol_models = return_models or RETURN_MODELS, vol_models or VOL_MODELS
    log.info("model_search: master matrix %s", x_master.shape)

    jobs, meta = [], {}
    for name, frame in tgt_frames.items():
        _, _, h_decl, kind = targets[name]
        h = session_horizon(frame, declared=h_decl)
        y_full = frame.set_index("origin_time")["value"]
        lags = make_target_lags(y_full, horizon=h, p=int(ev["ar_lags"])) if kind == "ret" else None
        for sample, (start, scheme) in samples.items():
            s0 = pd.Timestamp(start, tz="UTC")
            t = frame.loc[(frame["origin_time"] >= s0) & frame["value"].notna()].reset_index(drop=True)
            if kind == "vol":
                t = t.loc[t["value"] > 0].reset_index(drop=True)
            o = pd.DatetimeIndex(t["origin_time"].unique())
            x_full = x_master.reindex(o)
            x_full.attrs = dict(x_master.attrs)
            if lags is not None:
                x_full = x_full.join(lags.reindex(o))
                x_full.attrs = {"pit_grade": {**x_master.attrs.get("pit_grade", {}),
                                              **{c: "A" for c in lags.columns}}}
            cfg = dataclasses.replace(base_split, scheme=scheme)
            folds = make_splits(t, horizon=h, cfg=cfg, valid_origins=x_full.index)
            first_test = folds[0].test_start
            # benchmarks once per (target, sample)
            bdir = out / "benchmarks"
            bdir.mkdir(exist_ok=True)
            bfile = bdir / f"{_fname(name + '|' + sample)}.parquet"
            if not bfile.exists():
                if kind == "ret":
                    bf = {"zero": lambda: make_model("zero_return", horizon=h),
                          "rolling_mean_60": lambda: make_model("rolling_mean_60", horizon=h),
                          "ar": lambda: make_model("ar", horizon=h, lag_columns=list(lags.columns))}
                    xb = _columns(x_full, FAMILY_SETS["P"], ev, first_test)
                    res = walk_forward(lambda: make_model("zero_return", horizon=h), xb, t, folds, bf,
                                       model_id="zero_dup", is_synthetic=False, dropna_features=False)
                    bp = res.predictions.loc[res.predictions["model_id"] != "zero_dup"]
                else:
                    xb = x_full
                    parts = []
                    for bname, fac in {"har": lambda: make_model("har", horizon=h, rv_columns=VOL_COLS["har"],
                                                                 log=True, log_floor=0.01),
                                       "trailing_vol": lambda: make_model("trailing_vol", horizon=h,
                                                                          column=VOL_COLS["trailing"][h_decl])}.items():
                        r = walk_forward(fac, xb, t, folds, {}, model_id=bname, is_synthetic=False,
                                         dropna_features=False)
                        parts.append(r.predictions.loc[r.predictions["model_id"] == bname])
                    bp = pd.concat(parts)
                bp = bp[["origin_time", "fold_id", "model_id", "prediction", "actual"]]
                bp.to_parquet(bfile)
            for fs in family_sets:
                xs = _columns(x_full, family_sets[fs], ev, first_test)
                models = return_models if kind == "ret" else vol_models
                for m in models:
                    spec = {"id": f"{name}|{fs}|{m}|{sample}", "target": name, "features": fs, "model": m,
                            "sample": sample}
                    pfile = out / "specs" / f"{_fname(spec['id'])}.parquet"
                    if pfile.exists():
                        continue
                    meta[spec["id"]] = {**spec, "n_features": xs.shape[1], "horizon": h, "kind": kind}
                    jobs.append((spec, xs, t, folds, h, kind, pfile))
    (out / "specs").mkdir(exist_ok=True)
    old = json.loads((out / "specs.json").read_text()) if (out / "specs.json").exists() else {}
    (out / "specs.json").write_text(json.dumps({**old, **meta}, indent=1, default=str))
    log.info("model_search: %d specs to run", len(jobs))

    def _run(spec: dict, xs: pd.DataFrame, t: pd.DataFrame, folds: list, h: int, kind: str, pfile: Path) -> str:
        try:
            _predict(spec, xs, t, folds, h, kind).to_parquet(pfile)
            return f"ok {spec['id']}"
        except Exception as exc:  # recorded, never silently dropped
            (pfile.with_suffix(".error.txt")).write_text(f"{type(exc).__name__}: {exc}")
            return f"ERROR {spec['id']}: {type(exc).__name__}: {exc}"

    for msg in Parallel(n_jobs=n_jobs, verbose=5)(delayed(_run)(*j) for j in jobs):
        if msg.startswith("ERROR"):
            log.warning(msg)
    return out


def _load(run: Path, spec_id: str, target: str, sample: str) -> pd.DataFrame:
    """Per origin: fold_id, actual, prediction (spec) and every benchmark's prediction."""
    p = pd.read_parquet(run / "specs" / f"{_fname(spec_id)}.parquet").set_index("origin_time")
    b = pd.read_parquet(run / "benchmarks" / f"{_fname(target + '|' + sample)}.parquet")
    wide = b.pivot_table(index="origin_time", columns="model_id", values="prediction")
    actual = b.drop_duplicates("origin_time").set_index("origin_time")["actual"]
    return p.join(wide, how="inner").join(actual.rename("actual"), how="inner").dropna()


def _score(f: pd.DataFrame, kind: str, h: int) -> dict[str, Any]:
    if kind == "ret":
        lm = (f["actual"] - f["prediction"]) ** 2
        benches = {b: (f["actual"] - f[b]) ** 2 for b in ("zero", "rolling_mean_60", "ar") if b in f}
        principal = "zero"
    else:
        lm = pd.Series(qlike(f["actual"], f["prediction"]), index=f.index)
        benches = {b: pd.Series(qlike(f["actual"], f[b]), index=f.index) for b in ("har", "trailing_vol")}
        principal = "har"
    best = min(benches, key=lambda b: benches[b].mean())
    by_fold = pd.DataFrame({"m": lm, "b": benches[principal], "fold": f["fold_id"]}).groupby("fold").mean()
    return {"n": len(f), "metric": float(1 - lm.mean() / benches[principal].mean()),
            "metric_vs_best": float(1 - lm.mean() / benches[best].mean()), "best_benchmark": best,
            "fold_win_share": float((by_fold["m"] < by_fold["b"]).mean()), "n_folds": int(len(by_fold)),
            "dm_p": dm_from_loss_differential((lm - benches[principal]).to_numpy(), h).p_value,
            "dm_p_vs_best": dm_from_loss_differential((lm - benches[best]).to_numpy(), h).p_value,
            "hit_rate": float((np.sign(f["prediction"]) == np.sign(f["actual"])).mean()) if kind == "ret" else np.nan}


def rank(run: Path) -> pd.DataFrame:
    """Search-period scores of every spec; writes ``ranking.csv`` and the frozen ``top_specs.json`` (+ SHA-256)."""
    specs = json.loads((run / "specs.json").read_text())
    rows = []
    for sid, s in specs.items():
        if not (run / "specs" / f"{_fname(sid)}.parquet").exists():
            rows.append({**s, "status": "error"})
            continue
        f = _load(run, sid, s["target"], s["sample"])
        f = f.loc[f.index < SEARCH_END]  # SEARCH PERIOD ONLY
        if len(f) < 60:
            rows.append({**s, "status": "too_few_search_rows", "n": len(f)})
            continue
        rows.append({**s, "status": "ok", **_score(f, s.get("kind") or TARGETS[s["target"]][3], int(s["horizon"]))})
    r = pd.DataFrame(rows)
    r.to_csv(run / "ranking.csv", index=False)
    ok = r.loc[r["status"] == "ok"]
    top = {t: g.sort_values("metric", ascending=False).head(TOP_K)["id"].tolist() for t, g in ok.groupby("target")}
    blob = json.dumps(top, indent=1, sort_keys=True)
    (run / "top_specs.json").write_text(blob)
    (run / "top_specs.sha256").write_text(hashlib.sha256(blob.encode()).hexdigest())
    return r


def confirm(run: Path) -> pd.DataFrame:
    """Score the frozen top specs once on the confirmation period [SEARCH_END, holdout start)."""
    blob = (run / "top_specs.json").read_text()
    if hashlib.sha256(blob.encode()).hexdigest() != (run / "top_specs.sha256").read_text().strip():
        raise RuntimeError("top_specs.json changed after it was frozen")
    top = json.loads(blob)
    specs = json.loads((run / "specs.json").read_text())
    rows = []
    for t, ids in top.items():
        for rank_i, sid in enumerate(ids, 1):
            s = specs[sid]
            kind = s.get("kind") or TARGETS[t][3]
            f = _load(run, sid, s["target"], s["sample"])
            f = f.loc[f.index >= SEARCH_END]
            sc = _score(f, kind, int(s["horizon"]))
            rows.append({**s, "search_rank": rank_i, **sc})
    c = pd.DataFrame(rows)
    c["holm_p"] = holm(c["dm_p"])
    c["confirmed"] = (c["holm_p"] < 0.05) & (c["metric"] > 0)
    c.to_csv(run / "confirmation.csv", index=False)
    return c


__all__ = ["build", "confirm", "rank", "spec_grid"]


def _show(spec_id: str) -> str:
    """Spec id for a Markdown table ('|' would split the cell)."""
    return spec_id.replace("|", " · ")


V3_TARGETS = {  # D-068: later outright months and later month spreads
    **{f"M{k}_h{h}": ("mk_logret", {"k": k}, h, "ret") for k in (2, 3, 4) for h in (1, 5, 20)},
    **{f"{a}_h{h}": ("spread_change", {"which": a.lower().replace("-", "")}, h, "ret")
       for a in ("M2-M3", "M2-M4") for h in (5, 20)},
}


def report(run: Path, ranking: pd.DataFrame, confirmation: pd.DataFrame | None,
           title: str = "Exploratory model search (real data)") -> str:
    """Markdown report: search distribution per target, frozen top specs, confirmation (D-064)."""
    ok = ranking.loc[ranking["status"] == "ok"]
    out = [f"# {title}", "",
           "> **REAL DATA — EXPLORATORY SPECIFICATION SEARCH, NOT A TRADING RECOMMENDATION.** Protocol "
           "`docs/modelling_log.md` D-064: specs ranked on outer-test origins before 2024-01-01 only; the top "
           f"{TOP_K} per target were frozen (`top_specs.json`, SHA-256 `{(run / 'top_specs.sha256').read_text().strip()[:16]}…`) "
           "before the confirmation period 2024-01-01..2025-09-30 was scored. Holdout (from 2025-10-01) not evaluated.", "",
           "Metric: OOS R2 vs the zero (forward-curve) benchmark for returns and spread changes; QLIKE reduction vs HAR "
           "for realised vol. Positive = better than the benchmark.", "",
           "## Search period: distribution over all specs", "",
           "| target | specs run | errors | share > 0 | median | best | best spec |", "|---|---|---|---|---|---|---|"]
    for t in sorted(ok["target"].unique()):
        g = ok.loc[ok["target"] == t]
        err = int(((ranking["target"] == t) & (ranking["status"] != "ok")).sum())
        if g.empty:
            out.append(f"| {t} | 0 | {err} | — | — | — | — |")
            continue
        b = g.sort_values("metric", ascending=False).iloc[0]
        out.append(f"| {t} | {len(g)} | {err} | {(g['metric'] > 0).mean():.2f} | {g['metric'].median():.4f} | "
                   f"{b['metric']:.4f} | `{_show(b['id'])}` |")
    out += ["", "## Search period: by factor (median metric over specs)", ""]
    for col in ("features", "model", "sample"):
        piv = ok.pivot_table(index="target", columns=col, values="metric", aggfunc="median")
        out += [f"**{col}**", "", "| target | " + " | ".join(map(str, piv.columns)) + " |",
                "|---" * (len(piv.columns) + 1) + "|"]
        out += [f"| {t} | " + " | ".join("—" if pd.isna(v) else f"{v:.4f}" for v in row) + " |"
                for t, row in piv.iterrows()]
        out.append("")
    if confirmation is not None:
        out += ["## Confirmation period (frozen top specs, scored once)", "",
                f"Holm across {int(confirmation['dm_p'].notna().sum())} specs. Confirmed = Holm p < 0.05 and metric > 0.", "",
                "| target | rank | spec | n | search metric | metric vs principal | fold win share | HLN-DM p | Holm p | metric vs best "
                "(best) | hit rate | confirmed |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for _, r in confirmation.iterrows():
            hr = "—" if pd.isna(r["hit_rate"]) else f"{r['hit_rate']:.3f}"
            out.append(f"| {r['target']} | {r['search_rank']} | `{_show(r['id'])}` | {r['n']} | {r.get('search_metric', float('nan')):.4f} | {r['metric']:.4f} | "
                       f"{r['fold_win_share']:.2f} | {r['dm_p']:.4f} | {r['holm_p']:.4f} | {r['metric_vs_best']:.4f} "
                       f"({r['best_benchmark']}) | {hr} | {'YES' if r['confirmed'] else 'no'} |")
    return "\n".join(out) + "\n"


def confirm_with_combos(run: Path) -> pd.DataFrame:
    """``confirm`` plus (A1) the equal-weight mean of every spec of each target (D-068); one Holm across all."""
    top = confirm(run).assign(item="top spec")
    specs = json.loads((run / "specs.json").read_text())
    rows = []
    for t in sorted({s["target"] for s in specs.values()}):
        ids = [i for i, s in specs.items() if s["target"] == t and (run / "specs" / f"{_fname(i)}.parquet").exists()]
        kind, h = specs[ids[0]].get("kind", "ret"), int(specs[ids[0]]["horizon"])
        preds = pd.concat({i: pd.read_parquet(run / "specs" / f"{_fname(i)}.parquet").set_index("origin_time")["prediction"]
                           for i in ids}, axis=1)
        mean = np.exp(np.log(preds).mean(axis=1)) if kind == "vol" else preds.mean(axis=1)
        b = pd.read_parquet(run / "benchmarks" / f"{_fname(t + '|long_exp')}.parquet")
        wide = b.pivot_table(index="origin_time", columns="model_id", values="prediction")
        f = wide.join(b.drop_duplicates("origin_time").set_index("origin_time")[["actual", "fold_id"]])
        f = f.join(mean.rename("prediction"), how="inner").dropna(subset=["prediction", "actual"])
        f = f.loc[f.index >= SEARCH_END]
        rows.append({"item": "A1 mean of all specs", "target": t, "id": f"{t}|mean of {len(ids)} specs",
                     "search_rank": 0, **_score(f, kind, h)})
    c = pd.concat([top, pd.DataFrame(rows)], ignore_index=True)
    c["holm_p"] = holm(c["dm_p"])
    c["confirmed"] = (c["holm_p"] < 0.05) & (c["metric"] > 0)
    c.to_csv(run / "confirmation.csv", index=False)
    return c
