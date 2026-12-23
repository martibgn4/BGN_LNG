"""H5 on real data (D-060): do fundamentals forecast realised volatility (T8) better than price-only vol models?

Same targets, point-in-time features, folds, purge/embargo and locked holdout as every run; only the scoring
differs: QLIKE on variance against the best of {h-matched trailing vol, HAR(1,5,22) in logs}, and against a
price-only twin. ML models are fitted on ln(RV) and forecast exp(prediction). Reads only the live store.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ttf_forecaster.data.base import DataBundle
from ttf_forecaster.evaluation.backtest import walk_forward
from ttf_forecaster.evaluation.splits import SplitConfig, make_splits
from ttf_forecaster.evaluation.statistical_tests import dm_from_loss_differential, qlike
from ttf_forecaster.logging_config import get_logger
from ttf_forecaster.models.interface import make_model
from ttf_forecaster.pipelines.build_features import build_feature_matrix, load_feature_config
from ttf_forecaster.pipelines.real_h1 import load_live_bundle
from ttf_forecaster.pipelines.synthetic_e2e import _select_columns
from ttf_forecaster.settings import PROJECT_ROOT, load_config
from ttf_forecaster.targets import futures_targets
from ttf_forecaster.targets.common import CurveContext, session_horizon

log = get_logger(__name__)


@dataclass
class VolResult:
    world: str
    horizon: int
    n_origins: int
    n_features: int
    families: list[str]
    clean_pit: bool
    n_folds: int
    best_benchmark: str = ""
    pooled_qlike: dict[str, float] = field(default_factory=dict)
    pooled_qlike_ex_crisis: dict[str, float] = field(default_factory=dict)
    pooled_mse_var: dict[str, float] = field(default_factory=dict)
    fold_win_share: dict[str, float] = field(default_factory=dict)
    dm_vs_best: dict[str, Any] = field(default_factory=dict)
    dm_vs_price_only: dict[str, Any] = field(default_factory=dict)
    year_qlike: pd.DataFrame | None = None
    verdict: dict[str, dict[str, bool]] = field(default_factory=dict)
    frame: pd.DataFrame | None = None  # per origin: fold_id, actual and every model's forecast (D-062)


def _crisis(origins: pd.Series, start: str, end: str) -> np.ndarray:
    d = pd.DatetimeIndex(origins).tz_convert("Europe/Amsterdam").tz_localize(None).normalize()
    return np.asarray((d >= pd.Timestamp(start)) & (d <= pd.Timestamp(end)))


def _context(bundle: DataBundle, hub: str, config_dir: str | None) -> CurveContext:
    meta = bundle.contracts
    if len(meta) and "hub" in meta.columns:
        meta = meta.loc[meta["hub"] == hub]
    curve = bundle.curves.loc[bundle.curves["hub"] == hub]
    return CurveContext.from_curve(curve, meta if len(meta) else None, hub=hub, config_dir=config_dir)


def _wf(factory: Any, x: pd.DataFrame, targets: pd.DataFrame, folds: Any, model_id: str) -> pd.DataFrame:
    res = walk_forward(factory, x, targets, folds, {}, model_id=model_id, is_synthetic=False,
                       dropna_features=False)
    return res.predictions.loc[res.predictions["model_id"] == model_id,
                               ["origin_time", "fold_id", "prediction"]]


def feature_config(spec: dict[str, Any], ev: dict[str, Any], config_dir: str | None) -> dict[str, Any]:
    fc = load_feature_config(None if config_dir is None else Path(config_dir) / "features.yaml")
    for fam in ev["feature_families"]:
        fc["families"].setdefault(fam, {})["enabled"] = True
    for fam, params in (spec.get("feature_params") or {}).items():
        fc["families"].setdefault(fam, {}).setdefault("params", {}).update(params)
    return fc


def cached_features(bundle: DataBundle, spec: dict[str, Any], origins: pd.DatetimeIndex, cache: Path | None,
                    config_dir: str | None = None) -> pd.DataFrame:
    """Feature matrix for ``origins``, built once and cached as parquet + grades JSON under ``cache`` (git-ignored
    store). The key hashes the spec, the origins and the bundle sizes, so a changed store or spec rebuilds it."""
    ev = {**load_config("pipeline", config_dir)["evaluation"], **dict(spec.get("evaluation") or {})}
    key = hashlib.sha256(json.dumps({"spec": spec, "n_origins": len(origins), "first": str(origins.min()),
                                     "last": str(origins.max()), "obs": len(bundle.observations),
                                     "fc": len(bundle.forecasts), "curves": len(bundle.curves)},
                                    sort_keys=True, default=str).encode()).hexdigest()[:16]
    if cache is not None:
        mat, meta = cache / f"features_{key}.parquet", cache / f"features_{key}.json"
        if mat.exists() and meta.exists():
            x = pd.read_parquet(mat)
            x.attrs = {"pit_grade": json.loads(meta.read_text(encoding="utf-8"))}
            log.info("real_vol: feature cache hit %s", mat)
            return x
    x = build_feature_matrix(bundle, origins, feature_config(spec, ev, config_dir), families=ev["feature_families"])
    if cache is not None:
        cache.mkdir(parents=True, exist_ok=True)
        x.to_parquet(mat)
        meta.write_text(json.dumps(dict(x.attrs.get("pit_grade", {}))), encoding="utf-8")
    return x


def evaluate_vol(bundle: DataBundle, spec: dict[str, Any], *, horizon: int, label: str,
                 config_dir: str | None = None, features: pd.DataFrame | None = None) -> VolResult:
    """Run H5 (T8) for one horizon. ``spec`` is the ``configs/hypotheses.yaml`` entry; ``features`` (optional) is a
    prebuilt point-in-time matrix covering this horizon's origins (built per origin, so a superset is fine)."""
    ev = {**load_config("pipeline", config_dir)["evaluation"], **dict(spec.get("evaluation") or {})}
    vol = dict(spec["vol"])
    split_cfg = SplitConfig.from_config(load_config("backtests", config_dir))
    crisis = load_config("backtests", config_dir)["success_criteria"]["crisis_window"]
    ctx = _context(bundle, str(spec.get("hub", "TTF")), config_dir)
    targets = futures_targets.build_realised_vol(ctx, [horizon])
    h = session_horizon(targets, declared=horizon)
    first = pd.Timestamp(spec["first_origin"], tz="UTC")
    targets = targets.loc[(targets["origin_time"] >= first) & targets["value"].gt(0)].reset_index(drop=True)
    origins = pd.DatetimeIndex(targets["origin_time"].unique())

    if features is None:
        x_full = build_feature_matrix(bundle, origins, feature_config(spec, ev, config_dir),
                                      families=ev["feature_families"])
    else:
        x_full = features.reindex(origins)
        x_full.attrs = dict(features.attrs)
    first_test = make_splits(targets, horizon=h, cfg=split_cfg, valid_origins=x_full.index)[0].test_start
    x = _select_columns(x_full, ev, first_test)
    needed = [vol["trailing"][str(horizon)], *vol["har_columns"]]
    missing = [c for c in needed if c not in x.columns]
    if missing:
        raise ValueError(f"benchmark columns missing after selection: {missing}")
    grades = list(x.attrs["pit_grade"].values())
    clean = bool(grades) and all(g in ("A", "B") for g in grades)
    price_cols = [c for c in x.columns if c.split("__")[0] in ev["price_only_families"]]
    folds = make_splits(targets, horizon=h, cfg=split_cfg, valid_origins=x.index)

    log_t = targets.copy()
    log_t["value"] = np.log(log_t["value"])
    preds: dict[str, pd.DataFrame] = {}
    for m in ev["models"]:
        p = _wf(lambda n=m: make_model(n, horizon=h, config_dir=config_dir), x, log_t, folds, m)
        preds[m] = p.assign(prediction=np.exp(p["prediction"]))
    po = f"{ev['models'][0]}_price_only"
    p = _wf(lambda: make_model(ev["models"][0], horizon=h, config_dir=config_dir), x[price_cols], log_t, folds, po)
    preds[po] = p.assign(prediction=np.exp(p["prediction"]))
    preds["trailing_vol"] = _wf(lambda: make_model("trailing_vol", horizon=h, config_dir=config_dir,
                                                   column=vol["trailing"][str(horizon)]),
                                x, targets, folds, "trailing_vol")
    preds["har"] = _wf(lambda: make_model("har", horizon=h, config_dir=config_dir,
                                          rv_columns=list(vol["har_columns"]), log=True,
                                          log_floor=float(vol["har_log_floor"])),
                       x, targets, folds, "har")

    actual = targets.set_index("origin_time")["value"]
    frame = None
    for name, p in preds.items():
        s = p.set_index("origin_time")[["fold_id", "prediction"]].rename(columns={"prediction": name})
        frame = s if frame is None else frame.join(s[[name]], how="inner")
    frame = frame.join(actual.rename("actual"), how="inner").sort_index().dropna()
    names = list(preds)
    loss = pd.DataFrame({n: qlike(frame["actual"], frame[n]) for n in names}, index=frame.index)
    mse_var = {n: float(np.mean((frame["actual"] ** 2 - frame[n] ** 2) ** 2)) for n in names}
    ex = ~_crisis(pd.Series(frame.index), str(crisis["start"]), str(crisis["end"]))
    res = VolResult(world=label, horizon=h, n_origins=len(frame), n_features=x.shape[1],
                    families=list(ev["feature_families"]), clean_pit=clean, n_folds=frame["fold_id"].nunique())
    res.pooled_qlike = {n: float(loss[n].mean()) for n in names}
    res.pooled_qlike_ex_crisis = {n: float(loss.loc[ex, n].mean()) for n in names}
    res.pooled_mse_var = mse_var
    res.best_benchmark = min(("trailing_vol", "har"), key=lambda b: res.pooled_qlike[b])
    best = res.best_benchmark
    by_fold = loss.groupby(frame["fold_id"]).mean()
    sc = load_config("backtests", config_dir)["success_criteria"]
    for m in [*ev["models"], po]:
        res.fold_win_share[m] = float((by_fold[m] < by_fold[best]).mean())
        t = dm_from_loss_differential((loss[m] - loss[best]).to_numpy(), h)
        res.dm_vs_best[m] = {"stat": t.statistic, "p": t.p_value, "mean_d": t.mean_loss_diff}
    for m in ev["models"]:
        t = dm_from_loss_differential((loss[m] - loss[po]).to_numpy(), h)
        res.dm_vs_price_only[m] = {"stat": t.statistic, "p": t.p_value, "mean_d": t.mean_loss_diff}
        c1 = (res.n_folds >= int(sc["min_folds"]) and res.fold_win_share[m] >= float(sc["fold_win_share"])
              and res.dm_vs_best[m]["p"] < float(sc["dm_alpha"]) and clean)
        c2 = (res.pooled_qlike[m] < res.pooled_qlike[best]
              and res.pooled_qlike_ex_crisis[m] < res.pooled_qlike_ex_crisis[best])
        c3 = res.dm_vs_price_only[m]["p"] < 0.10
        res.verdict[m] = {"criterion_1": bool(c1), "criterion_2": bool(c2), "criterion_3": bool(c3),
                          "pass": bool(c1 and c2 and c3)}
    res.frame = frame.copy()
    yr = pd.DatetimeIndex(frame.index).tz_convert("Europe/Amsterdam").year
    res.year_qlike = loss.groupby(yr).mean()
    return res


def run_vol(name: str, *, config_dir: str | None = None) -> list[VolResult]:
    from ttf_forecaster.pipelines.real_run import hypothesis  # noqa: PLC0415

    spec = hypothesis(name, config_dir)
    root = PROJECT_ROOT / load_config("pipeline", config_dir)["real"]["store"]
    bundle = load_live_bundle(root)
    # Features once for every horizon (the slow step): the union of the horizons' origins, cached in the store.
    ctx = _context(bundle, str(spec.get("hub", "TTF")), config_dir)
    first = pd.Timestamp(spec["first_origin"], tz="UTC")
    origins = pd.DatetimeIndex(sorted({o for h in spec["horizons"]
                                       for o in futures_targets.build_realised_vol(ctx, [int(h)])["origin_time"]
                                       if o >= first}))
    x = cached_features(bundle, spec, origins, root / "features" / f"real_{name}_cache", config_dir)
    results = [evaluate_vol(bundle, spec, horizon=int(h), label=f"real_{name}_rv_h{h}", config_dir=config_dir,
                            features=x) for h in spec["horizons"]]
    for r in results:  # per-origin forecasts for later diagnostics (git-ignored store)
        out = root / "predictions" / r.world
        out.mkdir(parents=True, exist_ok=True)
        r.frame.reset_index().to_parquet(out / "vol_predictions.parquet")
    return results


def render(results: list[VolResult], title: str) -> str:
    """Markdown report for H5 runs."""
    out = [f"# {title}", "",
           "> **REAL DATA — RESEARCH RESULT, NOT A TRADING RECOMMENDATION.** Licensed data from the git-ignored live "
           "store, point-in-time per `docs/point_in_time_policy.md`; grade B series are lag-approximated. The locked "
           "holdout (origins from 2025-10-01) is NOT evaluated. Volatility skill is not directional skill.", "",
           "Loss: QLIKE on variance (lower is better). Design: `docs/modelling_log.md` D-060.", ""]
    for r in results:
        out += [f"## `{r.world}` (h = {r.horizon})", "",
                f"{r.n_origins} origins · {r.n_features} features · {r.n_folds} outer folds · families "
                f"{r.families} · clean PIT: **{r.clean_pit}** · best benchmark: `{r.best_benchmark}`", "",
                "| model | pooled QLIKE | ex-crisis QLIKE | MSE on variance | fold win share vs best | HLN-DM p vs best |",
                "|---|---|---|---|---|---|"]
        for m in r.pooled_qlike:
            dm = r.dm_vs_best.get(m, {})
            out.append(f"| `{m}` | {r.pooled_qlike[m]:.4f} | {r.pooled_qlike_ex_crisis[m]:.4f} | "
                       f"{r.pooled_mse_var[m]:.4f} | {r.fold_win_share.get(m, float('nan')):.2f} | "
                       f"{dm.get('p', float('nan')):.4f} |")
        out += ["", "| model | crit. 1 | crit. 2 | crit. 3 (vs price-only: p) | H5 pass |", "|---|---|---|---|---|"]
        for m, v in r.verdict.items():
            out.append(f"| `{m}` | {'PASS' if v['criterion_1'] else 'fail'} | {'PASS' if v['criterion_2'] else 'fail'} | "
                       f"{'PASS' if v['criterion_3'] else 'fail'} ({r.dm_vs_price_only[m]['p']:.4f}) | "
                       f"**{'PASS' if v['pass'] else 'fail'}** |")
        if r.year_qlike is not None:
            yq = r.year_qlike.round(4)
            out += ["", "QLIKE by calendar year:", "", "| year | " + " | ".join(f"`{c}`" for c in yq.columns) + " |",
                    "|---" * (len(yq.columns) + 1) + "|"]
            out += [f"| {y} | " + " | ".join(f"{v:.4f}" for v in row) + " |" for y, row in yq.iterrows()]
            out.append("")
    return "\n".join(out) + "\n"
