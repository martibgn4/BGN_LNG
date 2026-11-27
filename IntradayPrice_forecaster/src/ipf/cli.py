"""Command line.

    python -m ipf.cli rolls                       roll table vs exchange rules
    python -m ipf.cli run --panel p30             walk-forward, tabular models
    python -m ipf.cli foundation --panel p30 --model chronos2
    python -m ipf.cli summary --panel p30
    python -m ipf.cli run --panel p30 --holdout   ONLY after sign-off (see README)
"""
from __future__ import annotations

import argparse
import warnings

import pandas as pd


def main(argv=None):
    ap = argparse.ArgumentParser(prog="ipf")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("rolls")
    r = sub.add_parser("run")
    r.add_argument("--panel", required=True, choices=["p30", "p10"])
    r.add_argument("--instruments", nargs="*")
    r.add_argument("--holdout", action="store_true")
    r.add_argument("--workers", type=int, default=6)
    f = sub.add_parser("foundation")
    f.add_argument("--panel", required=True, choices=["p30", "p10"])
    f.add_argument("--model", required=True)
    f.add_argument("--instruments", nargs="*")
    f.add_argument("--context", type=int, default=512)
    f.add_argument("--holdout", action="store_true")
    s = sub.add_parser("summary")
    s.add_argument("--panel", required=True, choices=["p30", "p10"])
    s.add_argument("--holdout", action="store_true")
    a = ap.parse_args(argv)
    warnings.simplefilter("ignore")

    if a.cmd == "rolls":
        from ipf import config
        from ipf.data import loader, rolls
        for panel in ("p30", "p10"):
            raw = loader.load_panel(panel)
            for name, df in raw.items():
                c = config.data_cfg()["commodities"][name]
                t = rolls.detect_rolls(df, c["expiry_rule"], c["tz"])
                print(panel, name, f"{int(t.agrees_with_rule.sum())}/{len(t)} agree with rule")
                print(t[~t.agrees_with_rule].to_string() if (~t.agrees_with_rule).any() else "")
    elif a.cmd == "run":
        from ipf import pipeline
        if a.holdout:
            _confirm_holdout()
        pipeline.run_panel(a.panel, a.instruments, holdout=a.holdout, workers=a.workers)
        _print_summary(pipeline.summarise_panel(a.panel, a.holdout))
    elif a.cmd == "foundation":
        from ipf import pipeline
        from ipf.models import foundation
        if a.holdout:
            _confirm_holdout()
        foundation.run(a.panel, a.model, a.instruments, context=a.context, holdout=a.holdout)
        _print_summary(pipeline.summarise_panel(a.panel, a.holdout))
    elif a.cmd == "summary":
        from ipf import pipeline
        _print_summary(pipeline.summarise_panel(a.panel, a.holdout))


def _confirm_holdout():
    import os
    if os.environ.get("IPF_HOLDOUT_SIGNED_OFF") != "yes":
        raise SystemExit("Holdout is locked. Freeze the candidate list in docs/modelling_log.md, "
                         "then set IPF_HOLDOUT_SIGNED_OFF=yes.")


def _print_summary(df: pd.DataFrame):
    if not len(df):
        print("no predictions")
        return
    cols = ["instrument", "h", "label", "model", "n_days", "oos_r2", "dm_p", "pos_fold_frac",
            "hit", "ic", "net_per_trade", "net_sharpe", "passes_gate"]
    with pd.option_context("display.width", 250, "display.max_rows", 2000):
        print(df[cols].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
