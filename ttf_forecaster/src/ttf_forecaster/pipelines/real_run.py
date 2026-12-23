"""General real-data runner (D-058): one hypothesis from ``configs/hypotheses.yaml`` on the live store.

Same harness as H1 (``synthetic_e2e.evaluate_bundle``) with the hypothesis' ``evaluation`` / ``target`` overrides.
Reads ONLY the git-ignored store (``pipeline.yaml`` ``real.store``); no vendor call is made. The locked holdout
(``configs/backtests.yaml``) is excluded by the splitter and is never evaluated here.
"""
from __future__ import annotations

from typing import Any

import pandas as pd

from ttf_forecaster.data.storage import ParquetStore
from ttf_forecaster.logging_config import get_logger
from ttf_forecaster.pipelines.real_h1 import load_live_bundle
from ttf_forecaster.pipelines.synthetic_e2e import WorldResult, evaluate_bundle
from ttf_forecaster.settings import PROJECT_ROOT, load_config

log = get_logger(__name__)


def hypothesis(name: str, config_dir: str | None = None) -> dict[str, Any]:
    """One entry of ``configs/hypotheses.yaml``; raises KeyError with the known names."""
    cfg = load_config("hypotheses", config_dir)
    if name not in cfg:
        raise KeyError(f"unknown hypothesis {name!r}; known: {sorted(cfg)}")
    return dict(cfg[name])


def run_hypothesis(name: str, *, config_dir: str | None = None, run_tag: str | None = None,
                   horizons: list[int] | None = None) -> list[WorldResult]:
    """Run ``name`` for each of its horizons; artefacts go to the live store (is_synthetic=False)."""
    spec = hypothesis(name, config_dir)
    root = PROJECT_ROOT / load_config("pipeline", config_dir)["real"]["store"]
    bundle = load_live_bundle(root)
    store = ParquetStore(root)
    tag = run_tag or pd.Timestamp.now(tz="UTC").strftime("%Y%m%dT%H%M%S")
    target = dict(spec.get("target") or {})
    tid = target.get("builder", "m1_logret")
    results = []
    for h in horizons or spec["horizons"]:
        label = f"real_{name}_{tid}_h{h}"
        log.info("real_run_start", extra={"fields": {"label": label}})
        results.append(evaluate_bundle(bundle, label=label, run_id=f"{label}_{tag}", store=store,
                                       is_synthetic=False, config_dir=config_dir,
                                       first_origin=spec["first_origin"], horizon=int(h),
                                       evaluation_overrides=spec.get("evaluation"),
                                       target_overrides=target))
    return results
