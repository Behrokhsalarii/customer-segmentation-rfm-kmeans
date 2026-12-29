"""Score raw transactions with a trained artifact.

Input is a raw transaction file (xlsx or csv in the UCI or renamed column layout).
Output is one row per customer with actual values, the capped copies used by the
capped transform (suffix ``_capped``), the cluster id and the segment name.

Run from the repository root::

    python -m customer_segmentation.score --artifact artifacts/model.joblib \
        --input "data/raw/Online Retail.xlsx" --output reports/customer_segments.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from customer_segmentation.cleaning import CleaningPolicy, clean_transactions
from customer_segmentation.rfm import build_rfm, resolve_snapshot
from customer_segmentation.schema import check_contract, read_raw, standardize
from customer_segmentation.train import ARTIFACT_VERSION

OUTPUT_COLUMNS = [
    "customer_id",
    "segment",
    "cluster_id",
    "recency_days",
    "frequency",
    "monetary",
    "recency_days_capped",
    "frequency_capped",
    "monetary_capped",
    "tenure_days",
    "avg_basket",
    "orders_per_month",
    "country",
]


class ArtifactError(RuntimeError):
    """Raised when an artifact is missing, has the wrong version, or does not fit the input."""


def load_artifact(path: str | Path) -> dict[str, Any]:
    target = Path(path)
    if not target.exists():
        raise ArtifactError(f"artifact not found: {target}; run train first")
    artifact = joblib.load(target)
    if int(artifact.get("artifact_version", -1)) != ARTIFACT_VERSION:
        raise ArtifactError(f"artifact version {artifact.get('artifact_version')} is not supported")
    return artifact


def assign(centroids: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Nearest-centroid assignment with the same squared-Euclidean rule as K-Means.predict."""
    distances = ((matrix[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
    return distances.argmin(axis=1).astype(int)


def score_frame(artifact: dict[str, Any], frame: pd.DataFrame) -> pd.DataFrame:
    """Score standardized transactions with the artifact. Returns the output table."""
    cleaned = clean_transactions(frame, CleaningPolicy.from_config(artifact["cleaning_policy"]))
    snap = artifact["snapshot_policy"]
    snapshot = resolve_snapshot(cleaned.clean, snap["spec"], snap["offset_days"])
    rfm, _ = build_rfm(cleaned.clean, snapshot, artifact["monetary_policy"])
    if rfm.empty:
        raise ArtifactError("no customers with a positive purchase in the input")
    transform = artifact["transform"]
    matrix = transform.transform(rfm)
    labels = assign(artifact["centroids"], matrix)
    names = {int(k): v for k, v in artifact["naming_rule"]["names"].items()}
    bounds = artifact["caps"]["bounds"]
    out = pd.DataFrame(
        {
            "customer_id": rfm["customer_id"].astype(str).to_numpy(),
            "segment": [names[int(label)] for label in labels],
            "cluster_id": labels,
            "recency_days": rfm["recency_days"].to_numpy(dtype=float),
            "frequency": rfm["frequency"].to_numpy(dtype=float),
            "monetary": rfm["monetary"].to_numpy(dtype=float),
            "recency_days_capped": rfm["recency_days"].clip(*bounds["recency_days"]).to_numpy(dtype=float),
            "frequency_capped": rfm["frequency"].clip(*bounds["frequency"]).to_numpy(dtype=float),
            "monetary_capped": rfm["monetary"].clip(*bounds["monetary"]).to_numpy(dtype=float),
            "tenure_days": rfm["tenure_days"].to_numpy(dtype=float),
            "avg_basket": rfm["avg_basket"].to_numpy(dtype=float),
            "orders_per_month": rfm["orders_per_month"].to_numpy(dtype=float),
            "country": rfm["country"].astype(str).to_numpy(),
        }
    )
    for column in (
        "recency_days",
        "frequency",
        "monetary",
        "tenure_days",
        "avg_basket",
        "orders_per_month",
        "recency_days_capped",
        "frequency_capped",
        "monetary_capped",
    ):
        out[column] = out[column].round(4)
    return out.sort_values("customer_id").reset_index(drop=True)


def score_file(artifact_path: str | Path, input_path: str | Path, output_path: str | Path) -> dict[str, Any]:
    artifact = load_artifact(artifact_path)
    adapter = artifact["adapter"]
    raw = read_raw(input_path, csv_encoding=artifact["config"]["data"]["csv_encoding"])
    frame = standardize(raw, adapter["schema_profile"])
    check_contract(frame, None)
    table = score_frame(artifact, frame)
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(target, index=False, lineterminator="\n")
    return {"output": str(target), "customers": int(len(table)), "segments": table["segment"].value_counts().to_dict()}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score raw transactions with a trained artifact.")
    parser.add_argument("--artifact", default="artifacts/model.joblib")
    parser.add_argument("--input", required=True, help="raw transactions (xlsx or csv)")
    parser.add_argument("--output", default="reports/customer_segments.csv")
    args = parser.parse_args(argv)
    result = score_file(args.artifact, args.input, args.output)
    print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
