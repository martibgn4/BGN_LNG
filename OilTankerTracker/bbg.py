"""Bloomberg access: BSRCH COMDTY:SHIP for the fleet, TPD:DEX for port visits.

Two-step fleet pull, because one request for every field of ~11,700 product
tankers comes back empty (no error) after ~45 s:

1. roster: IMO + type for every in-service ship of each VESSEL_TYPE_4 (~1 s);
2. details: every field, asked for by IMO list in batches of ``IMO_BATCH``.
   A batch that comes back empty is halved and retried down to ``MIN_BATCH``.

The result is checked against the roster: any IMO the detail pull lost is
reported, never silently dropped.
"""

from __future__ import annotations

import contextlib
import dataclasses
import logging
import time
import warnings

import pandas as pd

from OilTankerTracker import config as C

log = logging.getLogger(__name__)


@contextlib.contextmanager
def _patient_bsrch():
    """Longer event timeouts for xbbg's bsrch pipeline during the block.

    xbbg 0.10.3 stops reading after ``max_timeouts`` cumulative waits and returns
    what it has, with no error (see memory: xbbg silent truncation). ``bsrch``
    imports the config factory at call time, so patching the module attribute works.
    """
    from xbbg.core import pipeline as pl

    orig = pl.bsrch_pipeline_config
    pl.bsrch_pipeline_config = lambda: dataclasses.replace(
        orig(), timeout=C.BSRCH_TIMEOUT_MS, max_timeouts=C.BSRCH_MAX_TIMEOUTS)
    try:
        yield
    finally:
        pl.bsrch_pipeline_config = orig


def bsrch(domain: str, params: dict) -> pd.DataFrame:
    from xbbg import blp  # lazy: the module imports without a terminal

    with warnings.catch_warnings(), _patient_bsrch():
        warnings.simplefilter("ignore")
        df = blp.bsrch(domain, params)
    return df if df is not None else pd.DataFrame()


def _ship(params: dict, fields) -> pd.DataFrame:
    return bsrch(C.DOMAIN, {**params, "OUTPUT": "|".join(fields)})


def pull_roster(vessel_types=C.VESSEL_TYPES) -> pd.DataFrame:
    """IMO, name and VESSEL_TYPE_4 of every in-service ship of the given types."""
    frames = []
    for vt in vessel_types:
        df = _ship({"VESSEL_TYPE_4": vt, "OPERATIONAL_STATUS": C.OPERATIONAL_STATUS},
                   ["IMO", "VESSEL_NAME", "VESSEL_TYPE_4"])
        if df.empty:
            raise RuntimeError(
                f"Roster BSRCH for {vt!r} came back empty: is the Terminal logged in?")
        df = df[df["Vessel Type 4"].astype(str).str.strip() == vt]
        frames.append(df)
        log.info("roster %s: %d ships", vt, len(df))
    roster = pd.concat(frames, ignore_index=True)
    roster["IMO"] = pd.to_numeric(roster["IMO"], errors="coerce")
    roster = roster.dropna(subset=["IMO"]).drop_duplicates("IMO")
    roster["IMO"] = roster["IMO"].astype("int64")
    return roster.reset_index(drop=True)


def _pull_batch(imos: list[int], fields: list[str]) -> list[pd.DataFrame]:
    df = _ship({"IMO": "|".join(str(i) for i in imos)}, fields)
    if len(df) or len(imos) <= C.MIN_BATCH:
        if df.empty:
            log.warning("batch of %d IMOs (first %s) came back empty", len(imos), imos[0])
        return [df]
    half = len(imos) // 2
    log.info("batch of %d came back empty; splitting", len(imos))
    return _pull_batch(imos[:half], fields) + _pull_batch(imos[half:], fields)


def pull_details(imos, fields=None) -> pd.DataFrame:
    """Every field in ``config.ALL_FIELDS`` for the given IMOs, raw Bloomberg labels."""
    fields = list(fields or C.ALL_FIELDS)
    imos = [int(i) for i in imos]
    frames = []
    for start in range(0, len(imos), C.IMO_BATCH):
        t0 = time.time()
        chunk = imos[start:start + C.IMO_BATCH]
        got = _pull_batch(chunk, fields)
        frames += got
        log.info("details %d-%d: %d rows in %.1fs", start, start + len(chunk),
                 sum(len(g) for g in got), time.time() - t0)
    frames = [f for f in frames if len(f)]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def check_fields(fields=None, sample_imo: int = 9410387) -> dict[str, bool]:
    """Which fields BSRCH accepts, tested one by one on one ship (an unknown
    field blanks the whole result, so a broken pull is diagnosed with this)."""
    out = {}
    for f in fields or C.ALL_FIELDS:
        if f == "IMO":
            continue
        out[f] = len(_ship({"IMO": str(sample_imo)}, ["IMO", f])) > 0
    return out


def pull_tpd(bikey: str) -> pd.DataFrame:
    """One saved TPD:DEX port-visit search (2,000 newest rows at most)."""
    return bsrch("TPD:DEX", {"BIKEY": bikey})
