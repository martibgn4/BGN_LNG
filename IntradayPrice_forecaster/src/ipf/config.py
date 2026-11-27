"""Load the YAML configs. One place, so paths resolve the same way everywhere."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "config"


@lru_cache
def load(name: str) -> dict:
    with open(CONFIG_DIR / f"{name}.yaml", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def data_cfg() -> dict:
    return load("data")


def instruments_cfg() -> dict:
    return load("instruments")


def experiment_cfg() -> dict:
    return load("experiment")


def cache_dir() -> Path:
    p = PROJECT_ROOT / data_cfg()["cache_dir"]
    p.mkdir(parents=True, exist_ok=True)
    return p


def output_dir() -> Path:
    p = PROJECT_ROOT / "output"
    p.mkdir(parents=True, exist_ok=True)
    return p
