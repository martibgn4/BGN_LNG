"""Saving result tables as CSV.

Desk rule (trader, 23-Nov-26): a CSV we save holds no more than 3 decimals. The workbooks and
the Python model keep full precision; only the CSV copy is rounded.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

CSV_DECIMALS = 3


def write_csv(frame: pd.DataFrame, path: str | Path, decimals: int = CSV_DECIMALS, **to_csv_kwargs) -> Path:
    """Write ``frame`` to ``path`` with every float rounded to ``decimals`` (3 by default).

    Text, dates and integer columns are written as they are; -0.0 from rounding is written as 0.0.
    """
    out = frame.copy()
    floats = out.select_dtypes("float").columns
    out[floats] = out[floats].round(decimals) + 0.0
    out.to_csv(path, **to_csv_kwargs)
    return Path(path)
