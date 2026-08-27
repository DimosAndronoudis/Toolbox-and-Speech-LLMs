"""YAML config loading with dotted access."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


class Config(dict):
    """Dict with attribute access, recursively."""

    def __getattr__(self, key: str) -> Any:
        try:
            value = self[key]
        except KeyError as e:
            raise AttributeError(key) from e
        return Config(value) if isinstance(value, dict) else value


def load_config(path: str | Path = "configs/base.yaml") -> Config:
    with open(path, "r", encoding="utf-8") as f:
        return Config(yaml.safe_load(f))
