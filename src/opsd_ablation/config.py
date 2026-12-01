"""YAML config loading with `base.yaml` + per-run overrides."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml


def _deep_update(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_update(out[k], v)
        else:
            out[k] = v
    return out


def _parse_value(s: str) -> Any:
    v = yaml.safe_load(s)
    if isinstance(v, str):  # YAML 1.1 reads "1e-5" as a string; accept it as a float
        try:
            return float(v)
        except ValueError:
            pass
    return v


def load_config(path: str | Path, overrides: list[str] | None = None) -> dict:
    """Load a YAML config. A config may name a parent via `inherit: other.yaml`.

    `overrides` are dotted `key=value` strings, e.g. `train.lr=1e-5`.
    """
    path = Path(path)
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    parent = cfg.pop("inherit", None)
    if parent:
        cfg = _deep_update(load_config(path.parent / parent), cfg)
    for item in overrides or []:
        key, _, value = item.partition("=")
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = _parse_value(value)
    return cfg
