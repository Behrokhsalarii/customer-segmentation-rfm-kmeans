from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest
import yaml

REPO = Path(__file__).resolve().parents[1]
FIXTURE = REPO / "tests" / "fixtures" / "transactions_fixture.csv"
DEFAULT_CONFIG = REPO / "config" / "default.yaml"
REAL_RAW = REPO / "data" / "raw" / "Online Retail.xlsx"


def fixture_config(tmp_path: Path, *, k: int = 4, transform: str = "quantile_normal") -> dict[str, Any]:
    """Default configuration pointed at the hand-built fixture, with k and transform set."""
    cfg = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    cfg["data"]["raw_path"] = str(FIXTURE)
    cfg["data"]["expected_rows"] = sum(1 for _ in FIXTURE.open(encoding="utf-8")) - 1
    cfg["clustering"]["k"] = k
    cfg["clustering"]["n_init"] = 10
    cfg["transform"] = transform
    cfg["paths"] = {"reports": str(tmp_path / "reports"), "figures": str(tmp_path / "figures"), "artifacts": str(tmp_path)}
    return cfg


def write_decision_log(path: Path, cfg: dict[str, Any], *, chosen_k: int | None = None, transform: str | None = None) -> Path:
    """Write a decision log whose front-matter matches cfg unless overridden."""
    path.parent.mkdir(parents=True, exist_ok=True)
    front = {
        "chosen_k": int(chosen_k if chosen_k is not None else cfg["clustering"]["k"]),
        "transform": transform if transform is not None else cfg["transform"],
        "features": list(cfg["rfm"]["features"]),
        "rule_version": str(cfg["decision"]["rule_version"]),
        "monetary_policy": cfg["rfm"]["monetary_policy"],
    }
    path.write_text("---\n" + yaml.safe_dump(front, sort_keys=False) + "---\n\n# Test decision log\n", encoding="utf-8")
    return path


@pytest.fixture
def cfg(tmp_path: Path) -> dict[str, Any]:
    return fixture_config(tmp_path)


@pytest.fixture
def cfg_copy(cfg: dict[str, Any]) -> dict[str, Any]:
    return copy.deepcopy(cfg)
