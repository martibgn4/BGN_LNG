"""Platts eWindow Market-on-Close tape, Asia LNG derivatives (JKM swaps), for the morning brief's MOC flow section (user
request 2026-10-28: the two counterparty-flow charts of the desk report, ``Data/lng_report/platts.py``). Licensed data;
the tape lives only in the git-ignored store (``data/live/side/jkm_moc_trades.parquet``).

``from_api()`` pulls every consummated trade (``spgci.EWindowMarketData().get_botes``, all pages: the tape goes back to
2020-07, ~13.5k trades, ~16 s). The desk report reads page 1 only (the last ~1,000 trades); the brief keeps the whole tape
and chooses its own window. Market and products: ``configs/sources/platts_moc.yaml``. Credentials as in ``data/liquefaction.py``: the arguments if given, else the environment.
Each pull replaces the stored tape (it is the full history every time).
"""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

from ttf_forecaster.data.liquefaction import CredentialsMissing
from ttf_forecaster.settings import load_config

SIDE_FILE = "jkm_moc_trades.parquet"
COLUMNS = ["product", "update_time", "price", "order_quantity", "buyer_mnemonic", "seller_mnemonic", "market_maker_mnemonic"]


def tidy(botes: pd.DataFrame) -> pd.DataFrame:
    df = botes[COLUMNS].copy()
    df["update_time"] = pd.to_datetime(df["update_time"])
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df["order_quantity"] = pd.to_numeric(df["order_quantity"], errors="coerce")
    for c in ("buyer_mnemonic", "seller_mnemonic", "market_maker_mnemonic"):
        df[c] = df[c].astype(str).str.strip().str.upper()
    return df.dropna(subset=["update_time", "order_quantity"]).sort_values("update_time").reset_index(drop=True)


def from_api(user: str | None = None, pw: str | None = None, appkey: str | None = None) -> pd.DataFrame:
    user, pw = user or os.environ.get("SPGCI_USERNAME"), pw or os.environ.get("SPGCI_PASSWORD")
    appkey = appkey if appkey is not None else os.environ.get("SPGCI_APPKEY", "")
    if not user or not pw:
        raise CredentialsMissing("Set SPGCI_USERNAME and SPGCI_PASSWORD in your environment (or pass --desk-credentials) "
                                 "to pull the MOC tape from the S&P Global API.")
    import spgci as ci  # noqa: PLC0415

    src = load_config("sources/platts_moc")
    if src["status"] != "known":
        raise RuntimeError(f"configs/sources/platts_moc.yaml: status {src['status']!r}, not known")
    ci.set_credentials(user, pw, appkey)
    return tidy(ci.EWindowMarketData().get_botes(market=src["market"], order_state="consummated", paginate=True))


def save(df: pd.DataFrame, root: Path) -> Path:
    path = Path(root) / "side" / SIDE_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    df.assign(snapshot_time=pd.Timestamp.now(tz="UTC")).to_parquet(path, index=False)
    return path


def load(root: Path) -> pd.DataFrame:
    path = Path(root) / "side" / SIDE_FILE
    return pd.read_parquet(path) if path.exists() else pd.DataFrame(columns=COLUMNS)
