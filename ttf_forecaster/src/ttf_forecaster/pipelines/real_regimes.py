"""H6 (D-062): regime-conditional evaluation of stored out-of-sample forecasts. No refit, no new model.

For each stored run and model, per PIT rule regime: n, loss reduction vs the run's principal benchmark, one-sided
HLN-DM p (HAC lag h-1 on the regime's origins in time order), Holm across every tested cell, and the same loss
reduction with the crisis window removed. Reads only the live store.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from ttf_forecaster.evaluation.statistical_tests import dm_from_loss_differential, qlike
from ttf_forecaster.pipelines.real_h1 import load_live_bundle
from ttf_forecaster.pipelines.synthetic_e2e import _regime_codes
from ttf_forecaster.settings import PROJECT_ROOT, load_config

MIN_N = 60
MODELS = ("ridge", "lightgbm")


@dataclass(frozen=True)
class RunSpec:
    run_id: str
    hypothesis: str
    kind: str  # "mse" (vs zero) or "qlike" (vs har)
    horizon: int


RUNS = (
    RunSpec("real_T3_h5_v4", "H1 T3b", "mse", 5), RunSpec("real_T3_h20_v4", "H1 T3c", "mse", 20),
    RunSpec("real_H3_m1_logret_h5_v1", "H3 T3b", "mse", 5), RunSpec("real_H3_m1_logret_h20_v1", "H3 T3c", "mse", 20),
    RunSpec("real_H3_T7a_spread_change_h5_v1", "H3 T7a h5", "mse", 5),
    RunSpec("real_H3_T7a_spread_change_h20_v1", "H3 T7a h20", "mse", 20),
    RunSpec("real_H5_rv_h5", "H5 T8 h5", "qlike", 5), RunSpec("real_H5_rv_h20", "H5 T8 h20", "qlike", 20),
)


def holm(p: pd.Series) -> pd.Series:
    """Holm step-down adjusted p-values (NaN entries are left NaN and not counted)."""
    q = p.dropna().sort_values()
    m = len(q)
    adj = np.maximum.accumulate([min(1.0, (m - i) * v) for i, v in enumerate(q.to_numpy())]) if m else []
    out = pd.Series(np.nan, index=p.index)
    out.loc[q.index] = adj
    return out


def _losses(run: RunSpec, root: Any) -> pd.DataFrame:
    """Per origin: model and benchmark losses for ``MODELS``; index origin_time (UTC)."""
    if run.kind == "qlike":
        f = pd.read_parquet(root / "predictions" / run.run_id / "vol_predictions.parquet").set_index("origin_time")
        out = pd.DataFrame({m: qlike(f["actual"], f[m]) for m in (*MODELS, "har")}, index=f.index)
        return out.rename(columns={"har": "bench"})
    p = pd.read_parquet(root / "predictions" / run.run_id / "predictions.parquet")
    wide = p.pivot_table(index="origin_time", columns="model_id", values="prediction")
    actual = p.drop_duplicates("origin_time").set_index("origin_time")["actual"]
    out = pd.DataFrame({m: (actual - wide[m]) ** 2 for m in MODELS}, index=wide.index)
    out["bench"] = (actual - wide["zero"]) ** 2
    return out.dropna()


def regime_table(runs: tuple[RunSpec, ...] = RUNS, config_dir: str | None = None) -> pd.DataFrame:
    root = PROJECT_ROOT / load_config("pipeline", config_dir)["real"]["store"]
    regimes = _regime_codes(load_live_bundle(root), config_dir)
    crisis = load_config("backtests", config_dir)["success_criteria"]["crisis_window"]
    rows = []
    for run in runs:
        loss = _losses(run, root).sort_index()
        reg = regimes.reindex(pd.DatetimeIndex(loss.index)).to_numpy()
        local = pd.DatetimeIndex(loss.index).tz_convert("Europe/Amsterdam").tz_localize(None).normalize()
        in_crisis = np.asarray((local >= pd.Timestamp(str(crisis["start"]))) & (local <= pd.Timestamp(str(crisis["end"]))))
        for label in pd.unique(pd.Series(reg).dropna()):
            mask = reg == label
            sub, sub_ex = loss.loc[mask], loss.loc[mask & ~in_crisis]
            for m in MODELS:
                n = int(mask.sum())
                red = 1.0 - sub[m].mean() / sub["bench"].mean()
                red_ex = (1.0 - sub_ex[m].mean() / sub_ex["bench"].mean()) if len(sub_ex) else np.nan
                p = (dm_from_loss_differential((sub[m] - sub["bench"]).to_numpy(), run.horizon).p_value
                     if n >= MIN_N else np.nan)
                rows.append({"hypothesis": run.hypothesis, "run_id": run.run_id, "model": m, "regime": str(label),
                             "n": n, "n_ex_crisis": int(len(sub_ex)), "loss_reduction": float(red),
                             "loss_reduction_ex_crisis": float(red_ex), "dm_p": p})
    t = pd.DataFrame(rows)
    t["holm_p"] = holm(t["dm_p"])
    t["supports_h6"] = (t["holm_p"] < 0.05) & (t["loss_reduction"] > 0) & (t["loss_reduction_ex_crisis"] > 0)
    return t


def render(t: pd.DataFrame) -> str:
    tested = int(t["dm_p"].notna().sum())
    out = ["# H6 — regime-conditional evaluation of the stored real-data forecasts", "",
           "> **REAL DATA — RESEARCH RESULT, NOT A TRADING RECOMMENDATION.** Out-of-sample forecasts of H1, H3 and H5 as "
           "stored; no refit. PIT rule regimes (`configs/regimes.yaml`). Holdout not evaluated. Design: "
           "`docs/modelling_log.md` D-062.", "",
           f"Cells tested (n >= {MIN_N}): {tested}; Holm across all of them. Loss reduction = 1 - loss_model / "
           "loss_benchmark (MSE vs zero for returns and spreads; QLIKE vs HAR for H5).", "",
           f"**H6 supported by any cell: {bool(t['supports_h6'].any())}**", "",
           "| hypothesis | model | regime | n | loss reduction | ex-crisis (n) | HLN-DM p | Holm p | supports H6 |",
           "|---|---|---|---|---|---|---|---|---|"]
    order = {"oversupplied": 0, "normal": 1, "tight": 2, "crisis": 3}
    t = t.assign(_o=t["regime"].map(order)).sort_values(["run_id", "model", "_o"])
    for _, r in t.iterrows():
        def f(v: float) -> str:
            return "—" if pd.isna(v) else f"{v:.4f}"
        out.append(f"| {r['hypothesis']} | `{r['model']}` | {r['regime']} | {r['n']} | {f(r['loss_reduction'])} | "
                   f"{f(r['loss_reduction_ex_crisis'])} ({r['n_ex_crisis']}) | {f(r['dm_p'])} | {f(r['holm_p'])} | "
                   f"{'YES' if r['supports_h6'] else 'no'} |")
    return "\n".join(out) + "\n"
