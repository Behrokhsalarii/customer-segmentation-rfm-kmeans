"""Train the segmentation model and write one joblib artifact.

The CLI refuses to run unless ``reports/decision_log.md`` exists and its ``chosen_k``
and ``transform`` match the configuration. The artifact holds everything scoring
needs: the schema adapter, the cleaning policy, the cap bounds, the fitted scaler
(inside the transform), the K-Means centroids, the naming rule, the snapshot policy
and the configuration.

Run from the repository root::

    python -m customer_segmentation.train --config config/default.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from customer_segmentation.cleaning import CleaningPolicy, clean_transactions
from customer_segmentation.clustering import fit_kmeans, require_decision_log
from customer_segmentation.config import load_config
from customer_segmentation.preprocessing import RFMTransform
from customer_segmentation.rfm import build_rfm, resolve_snapshot
from customer_segmentation.schema import check_contract, read_raw, standardize
from customer_segmentation.segments import name_clusters, population_thresholds, profile_segments
from customer_segmentation.utils import git_sha, library_versions, sha256_file, write_json

ARTIFACT_VERSION = 1


def prepare_rfm(frame: pd.DataFrame, cfg: dict[str, Any]) -> tuple[pd.DataFrame, pd.Timestamp, dict[str, Any], pd.DataFrame]:
    """Clean standardized transactions and build the customer table. Shared by training and scoring."""
    policy = CleaningPolicy.from_config(cfg["cleaning"])
    cleaned = clean_transactions(frame, policy)
    snapshot = resolve_snapshot(cleaned.clean, cfg["rfm"]["snapshot"], cfg["rfm"]["snapshot_offset_days"])
    rfm, exclusions = build_rfm(cleaned.clean, snapshot, cfg["rfm"]["monetary_policy"])
    return rfm, snapshot, {"funnel": cleaned.funnel, "exclusions": exclusions}, cleaned.audit


def capped_columns(rfm: pd.DataFrame, lower_q: float, upper_q: float) -> dict[str, tuple[float, float]]:
    """Winsorisation bounds for each feature, learned on the training population."""
    return {
        name: (float(rfm[name].quantile(lower_q)), float(rfm[name].quantile(upper_q))) for name in ("recency_days", "frequency", "monetary")
    }


def train(cfg: dict[str, Any], decision_log_path: str | Path, artifact_path: str | Path) -> dict[str, Any]:
    log = require_decision_log(decision_log_path, k=cfg["clustering"]["k"], transform=cfg["transform"])
    features = tuple(log["features"])
    if not set(cfg["rfm"]["features"]) <= set(features):
        raise ValueError(f"decision log features {features} must include the RFM core {cfg['rfm']['features']}")
    if str(log.get("monetary_policy", cfg["rfm"]["monetary_policy"])) != str(cfg["rfm"]["monetary_policy"]):
        raise ValueError("config rfm.monetary_policy disagrees with the decision log")
    if str(log["rule_version"]) != str(cfg["decision"]["rule_version"]):
        raise ValueError("decision log rule_version differs from the configuration")

    raw_path = cfg["data"]["raw_path"]
    raw = read_raw(raw_path, csv_encoding=cfg["data"]["csv_encoding"])
    frame = standardize(raw, cfg["data"]["schema_profile"])
    contract = check_contract(frame, cfg["data"]["expected_rows"])
    rfm, snapshot, meta, _ = prepare_rfm(frame, cfg)

    weights = {name: float(cfg["weights"].get(name, 1.0)) for name in features}
    transform = RFMTransform(str(cfg["transform"]), features=features, weights=weights, random_state=int(cfg["project"]["seed"]))
    matrix = transform.fit_transform(rfm)
    model = fit_kmeans(matrix, int(cfg["clustering"]["k"]), int(cfg["project"]["seed"]), n_init=int(cfg["clustering"]["n_init"]))
    labels = model.labels_
    profile = profile_segments(rfm, labels)
    thresholds = population_thresholds(rfm, cfg["naming"])
    names = name_clusters(profile, thresholds)

    lower_q, upper_q = transform.lower_quantile, transform.upper_quantile
    artifact = {
        "artifact_version": ARTIFACT_VERSION,
        "adapter": {"schema_profile": cfg["data"]["schema_profile"], "expected_rows": cfg["data"]["expected_rows"]},
        "cleaning_policy": CleaningPolicy.from_config(cfg["cleaning"]).as_dict(),
        "monetary_policy": cfg["rfm"]["monetary_policy"],
        "snapshot_policy": {"spec": cfg["rfm"]["snapshot"], "offset_days": int(cfg["rfm"]["snapshot_offset_days"])},
        "caps": {"lower_quantile": lower_q, "upper_quantile": upper_q, "bounds": capped_columns(rfm, lower_q, upper_q)},
        "transform": transform,
        "features": list(features),
        "weights": weights,
        "centroids": np.asarray(model.cluster_centers_),
        "kmeans": model,
        "naming_rule": {
            "thresholds": thresholds,
            "names": {int(k): v for k, v in names.items()},
            "rule": "all-dimensions, see segments.py",
        },
        "decision_log": {
            "path": str(decision_log_path),
            "chosen_k": int(log["chosen_k"]),
            "transform": str(log["transform"]),
            "rule_version": str(log["rule_version"]),
        },
        "config": cfg,
        "provenance": {
            "raw_sha256": sha256_file(raw_path),
            "contract": contract,
            "git_sha": git_sha(),
            "library_versions": library_versions(),
            "snapshot": str(snapshot),
            "exclusions": meta["exclusions"],
            "funnel": meta["funnel"],
        },
    }
    target = Path(artifact_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, target, compress=3)
    write_metadata(target, artifact, decision_log_path)
    return {
        "artifact": str(target),
        "customers": int(len(rfm)),
        "k": int(cfg["clustering"]["k"]),
        "transform": str(cfg["transform"]),
        "names": artifact["naming_rule"]["names"],
        "centroid_sha256_16": _digest(artifact["centroids"]),
    }


def write_metadata(artifact_path: Path, artifact: dict[str, Any], decision_log_path: str | Path) -> Path:
    """Write artifacts/metadata.json: the audit record that accompanies the joblib file."""
    prov = artifact["provenance"]
    payload = {
        "artifact": str(artifact_path),
        "artifact_sha256": sha256_file(artifact_path),
        "artifact_version": artifact["artifact_version"],
        "chosen_k": artifact["decision_log"]["chosen_k"],
        "transform": artifact["decision_log"]["transform"],
        "features": artifact["features"],
        "weights": artifact["weights"],
        "monetary_policy": artifact["monetary_policy"],
        "cleaning_policy": artifact["cleaning_policy"],
        "snapshot_policy": artifact["snapshot_policy"],
        "snapshot": prov["snapshot"],
        "rule_version": artifact["decision_log"]["rule_version"],
        "decision_log": {"path": str(decision_log_path), "sha256": sha256_file(decision_log_path)},
        "raw_sha256": prov["raw_sha256"],
        "contract": prov["contract"],
        "funnel": prov["funnel"],
        "exclusions": prov["exclusions"],
        "names": artifact["naming_rule"]["names"],
        "centroids_sha256_16": _digest(artifact["centroids"]),
        "git_sha_at_training": prov["git_sha"],
        "library_versions": prov["library_versions"],
    }
    target = artifact_path.parent / "metadata.json"
    write_json(target, payload)
    return target


def _digest(values: np.ndarray) -> str:
    import hashlib

    return hashlib.sha256(np.ascontiguousarray(np.round(values, 12)).tobytes()).hexdigest()[:16]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train the RFM K-Means segmentation and save one artifact.")
    parser.add_argument("--config", default="config/default.yaml")
    parser.add_argument("--decision-log", default="reports/decision_log.md")
    parser.add_argument("--artifact", default="artifacts/model.joblib")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    result = train(cfg, args.decision_log, args.artifact)
    print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
