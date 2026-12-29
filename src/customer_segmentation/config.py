"""Load and validate the YAML run configuration."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

ALLOWED_TRANSFORMS = ("cap_standard", "log_robust", "quantile_normal")
ALLOWED_PROFILES = ("uci", "renamed")
ALLOWED_RETURNS = ("net", "gross")
REQUIRED_SECTIONS = (
    "project",
    "data",
    "cleaning",
    "rfm",
    "clustering",
    "validation",
    "decision",
    "naming",
    "backtest",
    "paths",
)


class ConfigError(ValueError):
    """Raised when the configuration is incomplete or contradicts itself."""


def load_config(path: str | Path) -> dict[str, Any]:
    """Read the YAML file and return a validated configuration dictionary."""
    with Path(path).open(encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    validate_config(cfg)
    return cfg


def validate_config(cfg: dict[str, Any]) -> None:
    """Fail fast on a missing section or a value outside its allowed set."""
    missing = [section for section in REQUIRED_SECTIONS if section not in cfg]
    if missing:
        raise ConfigError(f"missing configuration sections: {missing}")
    if cfg["data"]["schema_profile"] not in ALLOWED_PROFILES:
        raise ConfigError(f"schema_profile must be one of {ALLOWED_PROFILES}")
    if cfg["cleaning"]["returns"] not in ALLOWED_RETURNS:
        raise ConfigError(f"cleaning.returns must be one of {ALLOWED_RETURNS}")
    if cfg["rfm"]["monetary_policy"] not in ALLOWED_RETURNS:
        raise ConfigError(f"rfm.monetary_policy must be one of {ALLOWED_RETURNS}")
    transform = cfg.get("transform")
    if transform is not None and transform not in ALLOWED_TRANSFORMS:
        raise ConfigError(f"transform must be null or one of {ALLOWED_TRANSFORMS}")
    if cfg["cleaning"]["missing_customer_id"] != "exclude_from_rfm":
        raise ConfigError("missing_customer_id must be 'exclude_from_rfm'")
    k = cfg["clustering"]["k"]
    if k is not None and not (2 <= int(k) <= 20):
        raise ConfigError("clustering.k must be null or an integer in [2, 20]")
