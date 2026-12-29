"""Named tests for the release gates: refusal, fixture scoring, determinism, reproduction."""

from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from conftest import REAL_RAW, REPO, fixture_config, write_decision_log
from sklearn.metrics import adjusted_rand_score

from customer_segmentation import train as train_mod
from customer_segmentation.clustering import DecisionLogError

ENV_SRC = str(REPO / "src")


def _run(module: str, *args: str, cwd: Path = REPO, timeout: int = 600) -> subprocess.CompletedProcess[str]:
    """Run a CLI in a fresh Python process with src/ on the path (no Jupyter, no shared state)."""
    env = {"PYTHONPATH": ENV_SRC, "PATH": "/usr/bin:/bin", "MPLCONFIGDIR": str(cwd / ".mplcache")}
    return subprocess.run([sys.executable, "-m", module, *args], cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout)


def _train_fixture(tmp_path: Path, cfg: dict) -> Path:
    log = write_decision_log(tmp_path / "decision_log.md", cfg)
    artifact = tmp_path / "model.joblib"
    train_mod.train(cfg, log, artifact)
    return artifact


def test_train_refuses_without_decision_log(tmp_path: Path) -> None:
    cfg = fixture_config(tmp_path)
    with pytest.raises(DecisionLogError, match="refuses to run without it"):
        train_mod.train(cfg, tmp_path / "missing.md", tmp_path / "model.joblib")
    assert not (tmp_path / "model.joblib").exists()


def test_train_refuses_when_config_k_disagrees_with_log(tmp_path: Path) -> None:
    cfg = fixture_config(tmp_path, k=4)
    log = write_decision_log(tmp_path / "decision_log.md", cfg, chosen_k=5)
    with pytest.raises(DecisionLogError, match="disagrees with decision log chosen_k"):
        train_mod.train(cfg, log, tmp_path / "model.joblib")


def test_train_refuses_when_transform_disagrees_with_log(tmp_path: Path) -> None:
    cfg = fixture_config(tmp_path, transform="quantile_normal")
    log = write_decision_log(tmp_path / "decision_log.md", cfg, transform="cap_standard")
    with pytest.raises(DecisionLogError, match="disagrees with decision log transform"):
        train_mod.train(cfg, log, tmp_path / "model.joblib")


def test_fixture_fresh_process_score_whale_not_champion(tmp_path: Path) -> None:
    """G3: the score CLI, in a fresh process, on the hand-built fixture.

    The one-off whale C9999 (Frequency 1, Monetary 10,000) must not be named Champions.
    Loyal customers C1001-C1006 must be Champions.
    """
    cfg = fixture_config(tmp_path)
    artifact = _train_fixture(tmp_path, cfg)
    output = tmp_path / "fixture_segments.csv"
    result = _run(
        "customer_segmentation.score", "--artifact", str(artifact), "--input", str(Path(cfg["data"]["raw_path"])), "--output", str(output)
    )
    assert result.returncode == 0, result.stderr
    table = pd.read_csv(output, dtype={"customer_id": str})
    whale = table.loc[table["customer_id"] == "9999"].iloc[0]
    assert whale["frequency"] == 1
    assert whale["segment"] != "Champions"
    loyal = table.loc[table["customer_id"].isin([f"100{i}" for i in range(1, 7)])]
    assert len(loyal) == 6
    assert (loyal["segment"] == "Champions").all(), loyal[["customer_id", "segment"]]
    assert "C1001" not in table["customer_id"].tolist()
    assert not table["customer_id"].str.len().eq(0).any()


def test_determinism_same_seed_gives_identical_centroids_and_labels(tmp_path: Path) -> None:
    """G4: two independent training runs with the same seed produce identical centroids and labels (ARI == 1)."""
    cfg = fixture_config(tmp_path)
    log = write_decision_log(tmp_path / "decision_log.md", cfg)
    first = train_mod.train(cfg, log, tmp_path / "a.joblib")
    second = train_mod.train(cfg, log, tmp_path / "b.joblib")
    assert first["centroid_sha256_16"] == second["centroid_sha256_16"]
    a = joblib.load(tmp_path / "a.joblib")
    b = joblib.load(tmp_path / "b.joblib")
    assert np.array_equal(a["centroids"], b["centroids"])
    assert a["naming_rule"]["names"] == b["naming_rule"]["names"]
    from customer_segmentation.score import score_file

    out_a = score_file(tmp_path / "a.joblib", cfg["data"]["raw_path"], tmp_path / "sa.csv")
    out_b = score_file(tmp_path / "b.joblib", cfg["data"]["raw_path"], tmp_path / "sb.csv")
    la = pd.read_csv(tmp_path / "sa.csv")["cluster_id"]
    lb = pd.read_csv(tmp_path / "sb.csv")["cluster_id"]
    assert adjusted_rand_score(la, lb) == 1.0
    assert hashlib.sha256((tmp_path / "sa.csv").read_bytes()).hexdigest() == hashlib.sha256((tmp_path / "sb.csv").read_bytes()).hexdigest()
    assert out_a["customers"] == out_b["customers"]


@pytest.mark.skipif(not REAL_RAW.exists(), reason="raw UCI file not downloaded (run scripts/download_data.py)")
def test_score_cli_reproduces_shipped_customer_segments(tmp_path: Path) -> None:
    """G5: the score CLI reproduces reports/customer_segments.csv byte for byte from raw transactions."""
    shipped = REPO / "reports" / "customer_segments.csv"
    assert shipped.exists(), "run train and score first"
    result = _run(
        "customer_segmentation.score",
        "--artifact",
        str(REPO / "artifacts" / "model.joblib"),
        "--input",
        str(REAL_RAW),
        "--output",
        str(tmp_path / "repro.csv"),
        timeout=900,
    )
    assert result.returncode == 0, result.stderr
    assert hashlib.sha256((tmp_path / "repro.csv").read_bytes()).hexdigest() == hashlib.sha256(shipped.read_bytes()).hexdigest()
