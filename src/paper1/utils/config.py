"""Configuration loading and merging utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import yaml


def load_yaml(path: Union[str, Path]) -> Dict[str, Any]:
    """Load a YAML file and return as a dict."""
    with open(path, "r") as f:
        return yaml.safe_load(f) or {}


def merge_configs(*configs: Dict[str, Any]) -> Dict[str, Any]:
    """
    Recursively merge multiple config dicts.
    Later configs override earlier ones.
    """
    result: Dict[str, Any] = {}
    for cfg in configs:
        _deep_update(result, cfg)
    return result


def _deep_update(base: Dict, override: Dict) -> Dict:
    """Recursively update base dict with override dict."""
    for key, value in override.items():
        if (
            key in base
            and isinstance(base[key], dict)
            and isinstance(value, dict)
        ):
            _deep_update(base[key], value)
        else:
            base[key] = value
    return base


def load_experiment_config(
    config_files: List[Union[str, Path]],
    overrides: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Load and merge a list of YAML config files.

    Parameters
    ----------
    config_files:
        List of paths to YAML config files. Applied in order (later overrides earlier).
    overrides:
        Optional dict of key-value overrides applied last.

    Returns
    -------
    Merged configuration dict.
    """
    configs = [load_yaml(f) for f in config_files]
    merged = merge_configs(*configs)
    if overrides:
        merged = merge_configs(merged, overrides)
    return merged


def get_config_value(cfg: Dict, key_path: str, default: Any = None) -> Any:
    """
    Get a nested config value using dot notation.

    Example
    -------
    get_config_value(cfg, "training.learning_rate", default=1e-3)
    """
    keys = key_path.split(".")
    current = cfg
    for key in keys:
        if not isinstance(current, dict) or key not in current:
            return default
        current = current[key]
    return current
