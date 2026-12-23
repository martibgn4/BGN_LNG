"""Expanding-window walk-forward folds with purging, and the holdout lock."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ipf import config


class HoldoutLocked(RuntimeError):
    pass


@dataclass
class Fold:
    k: int
    train: np.ndarray       # boolean row masks
    test: np.ndarray
    test_start: pd.Timestamp
    test_end: pd.Timestamp


def holdout_start() -> pd.Timestamp:
    return pd.Timestamp(config.experiment_cfg()["holdout_start"], tz="UTC")


def paper_start() -> pd.Timestamp:
    return pd.Timestamp(config.experiment_cfg()["paper_start"], tz="UTC")


def folds(index: pd.DatetimeIndex, panel: str, horizon_min: int, bar_min: int,
          holdout: bool = False, paper: bool = False) -> list[Fold]:
    """Monthly folds. Train rows end ``embargo`` bars plus the horizon before
    test start, so no training target overlaps the test window.

    Development folds stop at the holdout start. ``holdout=True`` returns one
    fold: train on everything before the holdout, test on the holdout.
    ``paper=True`` returns one fold for paper tracking (D-017): train on
    everything before ``paper_start``, test on everything from it.
    """
    ex = config.experiment_cfg()
    wf = ex["walk_forward"]
    gap = pd.Timedelta(minutes=horizon_min + wf["embargo_bars"] * bar_min)
    h0 = holdout_start()
    if paper:
        p0 = paper_start()
        return [Fold(0, np.asarray(index < p0 - gap), np.asarray(index >= p0), p0,
                     index.max() + pd.Timedelta(minutes=1))]
    if holdout:
        edges = [h0, index.max() + pd.Timedelta(minutes=1)]
    else:
        first = (index.min() + pd.Timedelta(days=wf["min_train_days"][panel])).normalize()
        first = (first + pd.offsets.MonthBegin(0)) if first.day != 1 else first
        edges = list(pd.date_range(first, h0, freq="MS", tz="UTC"))
        if edges[-1] < h0:
            edges.append(h0)
    out = []
    for k, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
        train = np.asarray(index < a - gap)
        test = np.asarray((index >= a) & (index < b))
        if not holdout:
            test &= np.asarray(index < h0)
        out.append(Fold(k, train, test, a, b))
    return out


def assert_no_holdout(index: pd.DatetimeIndex, mask: np.ndarray) -> None:
    if np.any(index[mask] >= holdout_start()):
        raise HoldoutLocked("development code touched holdout rows")
