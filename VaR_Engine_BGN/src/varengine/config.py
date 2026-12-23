"""YAML config access. No calibrated number lives in a .py file in this package.

`tests/test_no_magic_numbers.py` fails on any float literal outside
{0.0, 1.0, -1.0}, the same rule NWEBasisModel and GasImbalanceModel enforce.
Config is loaded into plain dicts and passed explicitly, so tests can hand the
engine a synthetic config without touching the files on disk.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "config"
CACHE_DIR = PROJECT_ROOT / "data_cache"
OUTPUT_DIR = PROJECT_ROOT / "output"


class ConfigError(RuntimeError):
    """A config file is missing, malformed, or missing a required key."""


def load(name: str, config_dir: Path = CONFIG_DIR) -> dict[str, Any]:
    path = Path(config_dir) / f"{name}.yaml"
    if not path.exists():
        raise ConfigError(f"missing config file {path}")
    with path.open(encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def get(cfg: dict[str, Any], *keys: str) -> Any:
    """Nested lookup that names the full missing path instead of a bare KeyError.

    Never takes a default: a missing setting is a config bug, not something to
    default around.
    """
    node: Any = cfg
    trail: list[str] = []
    for key in keys:
        trail.append(key)
        if not isinstance(node, dict) or key not in node:
            raise ConfigError(f"config is missing {'.'.join(trail)}")
        node = node[key]
    return node


def config_hash(*cfgs: dict[str, Any]) -> str:
    """Stable short hash of the config a run used, stamped on every report."""
    blob = json.dumps(cfgs, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:12]
