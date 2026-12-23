"""Time-series foundation models: zero-shot and fine-tuned, cached once per origin.

Series fed to the models: for each instrument, its core-session bars in trading
time (overnight gaps collapsed). The series is the cumulative sum of
fixed-contract one-bar changes, which is the back-adjusted continuous series.
A forecast from it is a forecast of changes on the contract held at the origin,
so no roll leaks in.

For every forecast origin (core bar, all legs fresh, before the holdout unless
asked), the cache stores the forecast path of quantiles
QL = (0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95) for H = (b + h_max) / b steps,
in changes relative to the origin value. From one cache:
  * return forecasts: close = q50[h/b - 1]; exec = q50[h/b] - q50[0]
  * volatility forecasts: (q90 - q10)[h/b - 1] / 2.563 (normal-equivalent sd)
  * stacking features for the tabular models

Models:
  chronos2, chronos2_cov        Amazon Chronos-2 (amazon/chronos-2)
  timestral_<size>, *_cov       Mistral Timestral (mistralai/Timestral-<size>)
  <any>_ft<k>                   fine-tuned on fold k's training window (models/finetune.py)
_cov variants add the three front-month continuous log-price series as past
covariates on the same bars.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from ipf import config, instruments as I, targets
from ipf.data.panel import Panel, build_panel
from ipf.evaluation import splits

QL = (0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95)
COVARIATES = ["TTF_M1", "HH_M1", "Brent_M1"]


# ------------------------------------------------------------------ series
def core_rows(P: Panel, ins: I.Instrument) -> np.ndarray:
    return np.flatnonzero(ins.in_core(P))


def continuous(P: Panel, ins: I.Instrument, rows: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(rows, series): back-adjusted value on the instrument's core rows."""
    rows = core_rows(P, ins) if rows is None else rows
    prev = np.r_[-1, rows[:-1]]
    d = ins.value_at(P, rows, rows) - ins.value_at(P, prev, rows)
    d = np.where(np.isfinite(d), d, 0.0)
    d[0] = 0.0
    return rows, np.cumsum(d)


def windows(series: np.ndarray, pos: np.ndarray, L: int) -> np.ndarray:
    """(n, L) context windows ending at positions ``pos`` (NaN-padded on the left)."""
    idx = pos[:, None] - L + 1 + np.arange(L)[None, :]
    out = np.where(idx >= 0, series[np.clip(idx, 0, None)], np.nan)
    return out


# ------------------------------------------------------------------ models
class Chronos2:
    def __init__(self, pipe=None):
        import torch
        from chronos import Chronos2Pipeline
        self.pipe = pipe or Chronos2Pipeline.from_pretrained(
            "amazon/chronos-2", device_map="cuda" if torch.cuda.is_available() else "cpu")

    def quantiles(self, ctx: np.ndarray, H: int, covs: np.ndarray | None = None) -> np.ndarray:
        """ctx (n, L); covs (n, C, L) or None -> (n, H, len(QL))."""
        if covs is not None:
            inputs = [{"target": ctx[i], "past_covariates": {f"c{j}": covs[i, j] for j in range(covs.shape[1])}}
                      for i in range(len(ctx))]
        else:
            inputs = list(ctx)
        q, _ = self.pipe.predict_quantiles(inputs, prediction_length=H, quantile_levels=list(QL),
                                           batch_size=512)
        return np.stack([x[0].float().cpu().numpy() for x in q])


class Timestral:
    def __init__(self, size: str, forecaster=None, max_context: int | None = None):
        import torch
        from timestral import TimestralForecaster
        self.fc = forecaster or TimestralForecaster.from_pretrained(
            f"mistralai/Timestral-{size}", device="cuda" if torch.cuda.is_available() else "cpu",
            max_context=max_context)
        self.idx = [self.fc.quantile_levels.index(q) for q in QL]

    def quantiles(self, ctx: np.ndarray, H: int, covs: np.ndarray | None = None, bs: int = 512) -> np.ndarray:
        out = []
        for i in range(0, len(ctx), bs):
            f = self.fc.forecast(ctx[i:i + bs, None, :], prediction_length=H,
                                 past_covariates=None if covs is None else covs[i:i + bs],
                                 clip_nonnegative=False)
            out.append(f.quantiles[:, 0][..., self.idx].float().cpu().numpy())
        return np.concatenate(out)


def load_model(name: str, context: int):
    base = name.replace("_cov", "")
    if base == "chronos2":
        return Chronos2()
    if base.startswith("timestral_"):
        return Timestral(base.split("_", 1)[1], max_context=max(context, 64))
    raise ValueError(name)


# ------------------------------------------------------------------ cache
def cache_path(panel: str, model: str, name: str, holdout: bool = False) -> Path:
    d = config.output_dir() / ("fm_cache_holdout" if holdout else "fm_cache") / panel / model
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{name}.npz"


def forecast_origins(P: Panel, ins: I.Instrument, holdout: bool) -> tuple[np.ndarray, np.ndarray]:
    """(core positions, grid rows) of the origins to forecast."""
    rows = core_rows(P, ins)
    ok = targets.origin_mask(P, ins)[rows]
    t = P.index[rows]
    h0 = splits.holdout_start()
    ok &= (t >= h0) if holdout else (t < h0)
    pos = np.flatnonzero(ok)
    return pos, rows[pos]


def run_cache(P: Panel, model_name: str, mdl, names: list[str], context: int, H: int,
              holdout: bool = False, origins_filter=None) -> None:
    cov_series = {}
    if model_name.endswith("_cov"):
        for cn in COVARIATES:
            cov_series[cn] = I.get(cn)
    for name in names:
        ins = I.get(name)
        rows, series = continuous(P, ins)
        pos, grid_rows = forecast_origins(P, ins, holdout)
        if origins_filter is not None:
            keep = origins_filter(P.index[grid_rows])
            pos, grid_rows = pos[keep], grid_rows[keep]
        if len(pos) == 0:
            continue
        t0 = time.time()
        ctx = windows(series, pos, context)
        anchor = series[pos]
        ctx = ctx - anchor[:, None]                       # forecast changes from the origin
        covs = None
        if cov_series:
            cs = []
            for cn, cins in cov_series.items():
                # covariate on the *target's* core rows, contracts as held at each row
                _, cser = continuous(P, cins, rows)
                cw = windows(cser, pos, context)
                cs.append(cw - cser[pos][:, None])
            covs = np.stack(cs, axis=1).astype(np.float32)
        ctx = pd.DataFrame(ctx).bfill(axis=1).fillna(0.0).to_numpy(np.float32)
        if covs is not None:
            covs = np.nan_to_num(covs, nan=0.0)
        q = mdl.quantiles(ctx, H, covs)
        np.savez_compressed(cache_path(P.name, model_name, name, holdout),
                            t=P.index[grid_rows].asi8, unit=np.array(P.index.unit), q=q.astype(np.float32))
        print(f"  {name} {model_name}: {len(pos)} origins, {time.time() - t0:.0f}s", flush=True)


def load_cache(panel: str, model: str, name: str, holdout: bool = False) -> tuple[pd.DatetimeIndex, np.ndarray]:
    z = np.load(cache_path(panel, model, name, holdout))
    t = pd.to_datetime(z["t"], unit=str(z["unit"]), utc=True)
    return pd.DatetimeIndex(t), z["q"]


def fm_frame(panel: str, model: str, name: str, bar_min: int, horizons: list[int],
             holdout: bool = False) -> pd.DataFrame:
    """Per-origin return and vol forecasts (and stacking features) from the cache."""
    t, q = load_cache(panel, model, name, holdout)
    med = q[..., QL.index(0.5)]
    f = {}
    for h in horizons:
        hb = h // bar_min
        f[f"ret_close_h{h}"] = med[:, hb - 1]
        f[f"ret_exec_h{h}"] = med[:, hb] - med[:, 0]
        f[f"sd_h{h}"] = (q[:, hb - 1, QL.index(0.9)] - q[:, hb - 1, QL.index(0.1)]) / 2.563
        f[f"skew_h{h}"] = ((q[:, hb - 1, QL.index(0.9)] + q[:, hb - 1, QL.index(0.1)] - 2 * med[:, hb - 1])
                           / np.maximum(q[:, hb - 1, QL.index(0.9)] - q[:, hb - 1, QL.index(0.1)], 1e-12))
    return pd.DataFrame(f, index=t)


def attach_return_predictions(panel: str, model: str, names: list[str], holdout: bool = False) -> None:
    """Add the model's return forecasts as a column of the tabular prediction files."""
    from ipf.pipeline import pred_dir
    ex = config.experiment_cfg()
    horizons = ex["panels"][panel]["horizons_min"]
    b = ex["panels"][panel]["bar_minutes"]
    for name in names:
        if not cache_path(panel, model, name, holdout).exists():
            continue
        fm = fm_frame(panel, model, name, b, horizons, holdout)
        for h in horizons:
            for lab in ex["labels"]:
                path = pred_dir(panel, holdout) / f"{name}__h{h}__{lab}.parquet"
                if not path.exists():
                    continue
                df = pd.read_parquet(path)
                df[model] = fm[f"ret_{lab}_h{h}"].reindex(df.index).to_numpy()
                df.to_parquet(path)


def run(panel: str, model: str, names: list[str] | None = None, context: int = 512,
        holdout: bool = False) -> None:
    P = build_panel(panel)
    ex = config.experiment_cfg()
    H = (P.bar_min + max(ex["panels"][panel]["horizons_min"])) // P.bar_min
    names = names or [i.name for i in I.all_instruments()]
    mdl = load_model(model, context)
    run_cache(P, model, mdl, names, context, H, holdout)
    attach_return_predictions(panel, model, names, holdout)
