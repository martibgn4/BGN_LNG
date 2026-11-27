"""Fine-tune foundation models per walk-forward fold, then cache their test forecasts.

For each fold, the model is fine-tuned only on data before that fold's training
cut (the same purge as the tabular models), pooled over all instruments. It then
forecasts that fold's test origins. Test forecasts from all folds go into one
cache file per instrument, under the model name, e.g. "timestral_28M_ft".

Timestral: own training loop on ``TimestralModel.predict_block``.
  - Pinball loss over the 21 quantile knots on the next ``H`` steps.
  - Random sign flips (the forecaster averages over the mirrored series at inference).
  - With ``known=True``, the model also gets known-future covariates on the same
    bars: time of day (sin, cos), "bar is in a settlement window", and "bar
    contains an EIA/API release". These are a published schedule, so not leakage.
Chronos-2: ``Chronos2Pipeline.fit`` (LoRA), on the continuous training series.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from ipf import config, instruments as I
from ipf.data.panel import Panel
from ipf.evaluation import splits
from ipf.features import build
from ipf.models import foundation as F


def known_covariates(P: Panel, ins: I.Instrument, rows: np.ndarray) -> np.ndarray:
    """(C, len(rows)) deterministic schedule covariates on grid rows."""
    lead = P.comms[ins.legs[0][0]]
    t = P.index[rows]
    loc = t.tz_convert(lead.tz)
    mod = (loc.hour * 60 + loc.minute).to_numpy()
    cal = build.calendar_features(P, ins).iloc[rows]
    settle = np.zeros(len(rows))
    for c in ins.commodities:
        m = cal[f"min_to_settle_{c}"].to_numpy()
        settle = np.maximum(settle, ((m <= 0) & (m > -P.bar_min - 15)).astype(float))
    release = np.zeros(len(rows))
    for name in ("eia_gas", "eia_oil", "api_oil"):
        s = cal[f"since_{name}"].to_numpy()
        release = np.maximum(release, (s < P.bar_min).astype(float))
    return np.stack([np.sin(2 * np.pi * mod / 1440), np.cos(2 * np.pi * mod / 1440), settle, release])


def _future_rows(rows: np.ndarray, pos: np.ndarray, H: int) -> np.ndarray:
    """Grid rows of the next H core bars after each position (clipped at the end)."""
    idx = np.clip(pos[:, None] + 1 + np.arange(H)[None, :], 0, len(rows) - 1)
    return rows[idx]


class _Data:
    """Continuous series and schedule covariates for every instrument."""

    def __init__(self, P: Panel, names: list[str]):
        self.P = P
        self.items = []
        for n in names:
            ins = I.get(n)
            rows, ser = F.continuous(P, ins)
            td = P.comms[ins.legs[0][0]].trade_date[rows]
            kc = known_covariates(P, ins, rows)
            self.items.append((n, ins, rows, ser, td, kc))

    def train_positions(self, cut: pd.Timestamp, L: int, H: int):
        out = []
        for j, (n, ins, rows, ser, td, kc) in enumerate(self.items):
            t = self.P.index[rows]
            k = np.arange(L, len(rows) - H)
            ok = (t[k + H] < cut) & (td[k] == td[k + H])
            out += [(j, kk) for kk in k[ok]]
        return out


def finetune_timestral(size: str, data: _Data, cut: pd.Timestamp, L: int, H: int, known: bool,
                       steps: int, lr: float, batch: int, seed: int = 0):
    import torch
    from timestral import TimestralForecaster
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    fc = TimestralForecaster.from_pretrained(f"mistralai/Timestral-{size}", device="cuda", max_context=L)
    model = fc.model
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    levels = torch.tensor(fc.quantile_levels, device="cuda")
    pos = data.train_positions(cut, L, H)
    if len(pos) < batch:
        raise RuntimeError("not enough training windows")
    for step in range(steps):
        pick = [pos[i] for i in rng.integers(0, len(pos), batch)]
        ctx, tgt, kcs = [], [], []
        for j, k in pick:
            _, _, rows, ser, _, kc = data.items[j]
            w = ser[k - L + 1:k + 1] - ser[k]
            ctx.append(w)
            tgt.append(ser[k + 1:k + 1 + H] - ser[k])
            kcs.append(kc[:, k - L + 1:k + 1 + H])
        ctx = torch.tensor(np.array(ctx), dtype=torch.float32, device="cuda")
        tgt = torch.tensor(np.array(tgt), dtype=torch.float32, device="cuda")
        kcs = torch.tensor(np.array(kcs), dtype=torch.float32, device="cuda") if known else None
        flip = torch.where(torch.rand(batch, device="cuda") < 0.5, -1.0, 1.0)
        ctx, tgt = ctx * flip[:, None], tgt * flip[:, None]
        if kcs is not None:
            kcs = kcs * flip[:, None, None]
        inputs = ctx[:, None, :]
        mask = torch.isfinite(inputs)
        rows_, mask_, role_ids, kf, kfm, n_tgt = fc._assemble_rows(inputs, mask, H, None, kcs)
        b, v_all, T = rows_.shape
        group_ids = torch.arange(b, device="cuda").repeat_interleave(v_all)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            q = model.predict_block(rows_.reshape(b * v_all, T), mask_.reshape(b * v_all, T), group_ids, 1,
                                    role_ids, kf, kfm)
        q = q.float().reshape(b, v_all, -1, q.shape[-1])[:, 0, :H, :]
        diff = tgt[..., None] - q
        loss = torch.maximum(levels * diff, (levels - 1) * diff).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 100 == 0 or step == steps - 1:
            print(f"    step {step} loss {loss.item():.6f}", flush=True)
    model.eval()
    return fc


def finetune_chronos(data: _Data, cut: pd.Timestamp, H: int, steps: int, lr: float, out_dir: str):
    from chronos import Chronos2Pipeline
    base = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map="cuda")
    series = []
    for n, ins, rows, ser, td, kc in data.items:
        t = data.P.index[rows]
        s = ser[t < cut]
        if len(s) > 200:
            series.append(s.astype(np.float32))
    return base.fit(series, prediction_length=H, finetune_mode="lora", learning_rate=lr, num_steps=steps,
                    batch_size=128, output_dir=out_dir, remove_printer_callback=True,
                    report_to="none", logging_steps=10 ** 9)


def forecast_timestral(fc, data: _Data, j: int, pos: np.ndarray, L: int, H: int, known: bool) -> np.ndarray:
    n, ins, rows, ser, td, kc = data.items[j]
    ctx = F.windows(ser, pos, L) - ser[pos][:, None]
    ctx = pd.DataFrame(ctx).bfill(axis=1).fillna(0.0).to_numpy(np.float32)
    idx = [fc.quantile_levels.index(q) for q in F.QL]
    out = []
    for i in range(0, len(pos), 512):
        p = pos[i:i + 512]
        kcs = None
        if known:
            cols = np.clip(p[:, None] - L + 1 + np.arange(L + H)[None, :], 0, kc.shape[1] - 1)
            kcs = np.transpose(kc[:, cols], (1, 0, 2)).astype(np.float32)
        f = fc.forecast(ctx[i:i + 512, None, :], prediction_length=H, known_covariates=kcs,
                        clip_nonnegative=False)
        out.append(f.quantiles[:, 0][..., idx].float().cpu().numpy())
    return np.concatenate(out)


def run(pn: str, model: str, P: Panel, L: int = 512, steps: int = 400, lr: float | None = None,
        batch: int = 128, folds_stage: str = "dev") -> None:
    """model: timestral_<size>_ft, timestral_<size>_ftk (known covariates), chronos2_ft."""
    import torch
    names = [i.name for i in I.all_instruments()]
    ex = config.experiment_cfg()
    H = (P.bar_min + max(ex["panels"][pn]["horizons_min"])) // P.bar_min
    data = _Data(P, names)
    acc = {n: ([], []) for n in names}
    gap_h = max(ex["panels"][pn]["horizons_min"])
    for f in splits.folds(P.index, pn, gap_h, P.bar_min):
        cut = P.index[f.train].max()
        t0 = time.time()
        print(f"  fold {f.k} test {f.test_start.date()} cut {cut}", flush=True)
        if model.startswith("timestral_"):
            size = model.split("_")[1]
            known = model.endswith("_ftk")
            fc = finetune_timestral(size, data, cut, L, H, known, steps,
                                    lr or {"5M": 1e-4, "28M": 3e-5, "123M": 1e-5, "209M": 1e-5}[size], batch)
        else:
            known = False
            pipe = finetune_chronos(data, cut, H, steps, lr or 1e-5,
                                    str(config.output_dir() / "ft_tmp" / f"{pn}_{f.k}"))
            ch = F.Chronos2(pipe)
        for j, (n, ins, rows, ser, td, kc) in enumerate(data.items):
            pos, grid = F.forecast_origins(P, ins, holdout=False)
            keep = f.test[grid]
            pos, grid = pos[keep], grid[keep]
            if not len(pos):
                continue
            if model.startswith("timestral_"):
                q = forecast_timestral(fc, data, j, pos, L, H, known)
            else:
                ctx = F.windows(ser, pos, L) - ser[pos][:, None]
                ctx = pd.DataFrame(ctx).bfill(axis=1).fillna(0.0).to_numpy(np.float32)
                q = ch.quantiles(ctx, H)
            acc[n][0].append(P.index[grid].asi8)
            acc[n][1].append(q)
        print(f"  fold {f.k} done {time.time() - t0:.0f}s", flush=True)
        torch.cuda.empty_cache()
    for n, (ts, qs) in acc.items():
        if ts:
            np.savez_compressed(F.cache_path(pn, model, n), t=np.concatenate(ts), unit=np.array(P.index.unit),
                                q=np.concatenate(qs).astype(np.float32))
