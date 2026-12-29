"""Unit tests for cleaning, snapshot, capping, naming and DBSCAN metrics."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from conftest import fixture_config

from customer_segmentation.cleaning import CleaningPolicy, clean_transactions
from customer_segmentation.clustering import fit_dbscan, kdistance_curve, knee_eps
from customer_segmentation.rfm import build_rfm, resolve_snapshot
from customer_segmentation.schema import read_raw, standardize
from customer_segmentation.segments import ARCHETYPE_LABELS, name_clusters
from customer_segmentation.validation import internal_metrics

FIXTURE = Path(__file__).parent / "fixtures" / "transactions_fixture.csv"


@pytest.fixture(scope="module")
def frame() -> pd.DataFrame:
    raw = read_raw(FIXTURE)
    return standardize(raw, "uci")


@pytest.fixture(scope="module")
def policy(tmp_path_factory) -> CleaningPolicy:  # type: ignore[no-untyped-def]
    return CleaningPolicy.from_config(fixture_config(tmp_path_factory.mktemp("cfg"))["cleaning"])


def test_cleaning_removes_missing_customer_duplicates_and_zero_price(frame: pd.DataFrame, policy: CleaningPolicy) -> None:
    result = clean_transactions(frame, policy)
    rules = dict(zip(result.audit["rule"], result.audit["rows_affected"], strict=True))
    assert rules["missing_customer_id"] == 1
    assert rules["exact_duplicates"] == 1
    assert rules["non_positive_price"] == 1
    assert "" not in result.clean["customer_id"].astype(str).tolist()
    assert result.funnel["input_rows"] == len(frame)
    assert result.funnel["final_rows"] == result.funnel["input_rows"] - result.funnel["removed_rows"]


def test_net_policy_keeps_cancellations_as_negative_revenue(frame: pd.DataFrame, policy: CleaningPolicy) -> None:
    result = clean_transactions(frame, policy)
    cancellations = result.clean.loc[result.clean["invoice"].str.startswith("C")]
    assert len(cancellations) == 1
    assert (cancellations["quantity"] < 0).all()
    rfm, _ = build_rfm(result.clean, resolve_snapshot(result.clean, "auto", 1), "net")
    c1002 = rfm.loc[rfm["customer_id"] == "1002"].iloc[0]
    gross_only, _ = build_rfm(result.clean, resolve_snapshot(result.clean, "auto", 1), "gross")
    assert c1002["monetary"] < gross_only.loc[gross_only["customer_id"] == "1002", "monetary"].iloc[0]


def test_non_product_stock_code_is_excluded(frame: pd.DataFrame, policy: CleaningPolicy) -> None:
    result = clean_transactions(frame, policy)
    assert "POST" not in set(result.clean["stock_code"])
    audit = result.audit.set_index("rule")
    assert int(audit.loc["non_product_stock_codes", "rows_affected"]) == 1


def test_snapshot_auto_is_last_valid_day_plus_one(frame: pd.DataFrame, policy: CleaningPolicy) -> None:
    result = clean_transactions(frame, policy)
    snapshot = resolve_snapshot(result.clean, "auto", 1)
    assert snapshot == pd.Timestamp("2011-12-06")


def test_capped_copies_are_exported_as_suffix_columns_and_actuals_are_kept(
    frame: pd.DataFrame, policy: CleaningPolicy, tmp_path: Path
) -> None:
    from customer_segmentation.score import OUTPUT_COLUMNS

    assert {"monetary", "monetary_capped", "frequency", "frequency_capped", "recency_days", "recency_days_capped"} <= set(OUTPUT_COLUMNS)
    result = clean_transactions(frame, policy)
    rfm, _ = build_rfm(result.clean, resolve_snapshot(result.clean, "auto", 1), "net")
    whale = rfm.loc[rfm["customer_id"] == "9999", "monetary"].iloc[0]
    assert whale > 9000  # actual monetary is not clipped in the actual column


def test_naming_is_neutral_when_no_archetype_fits() -> None:
    """A cluster that matches no archetype gets a neutral name built from its three dimensions."""
    thresholds = {
        "R_low": 10.0,
        "R_mid": 50.0,
        "R_high": 90.0,
        "F_mid": 3.0,
        "F_high": 6.0,
        "M_mid": 100.0,
        "M_high": 500.0,
        "M_whale": 1000.0,
    }
    profile = pd.DataFrame(
        {
            "cluster_id": [0],
            "recency_median": [60.0],
            "frequency_median": [2.0],
            "monetary_median": [150.0],
        }
    )
    names = name_clusters(profile, thresholds)
    assert names[0] == "Cluster A - lapsed, infrequent, high-value"
    assert ARCHETYPE_LABELS["champions"] not in names.values()


def test_dbscan_metrics_use_non_noise_points_and_report_coverage() -> None:
    rng = np.random.default_rng(1)
    dense = rng.normal(0, 0.1, size=(60, 2))
    far = rng.normal(5, 0.1, size=(60, 2))
    noise = np.array([[20.0, 20.0], [-20.0, 20.0]])
    X = np.vstack([dense, far, noise])
    curve = kdistance_curve(X, 5)
    eps = knee_eps(curve)
    labels = fit_dbscan(X, eps, 5)
    metrics = internal_metrics(X, labels)
    assert metrics["coverage"] == pytest.approx(120 / 122, abs=1e-3)
    assert metrics["noise_share"] == pytest.approx(2 / 122, abs=1e-3)
    assert metrics["n_clusters"] == 2
    assert np.isfinite(metrics["silhouette_assigned"])


def test_read_raw_rejects_unknown_file_type(tmp_path: Path) -> None:
    bad = tmp_path / "data.parquet"
    bad.write_text("x")
    from customer_segmentation.schema import ContractError

    with pytest.raises(ContractError):
        read_raw(bad)
