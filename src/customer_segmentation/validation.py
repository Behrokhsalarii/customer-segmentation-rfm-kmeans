"""Validation: noise-aware internal metrics, agreement (ARI/NMI), stability and temporal backtest.

Rules enforced here:
* Silhouette and Davies-Bouldin are computed on non-noise points only, and are always
  reported together with coverage (the share of points assigned to a cluster).
* Silhouette values are only compared inside one feature space.
* Stability is measured by refitting on subsamples and scoring every customer, then
  comparing against the full-data labels with the adjusted Rand index (ARI).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_score,
)

from customer_segmentation.clustering import fit_kmeans
from customer_segmentation.preprocessing import RFMTransform
from customer_segmentation.rfm import build_rfm
from customer_segmentation.segments import name_clusters, population_thresholds, profile_segments


def internal_metrics(features: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    """Metrics on assigned (non-noise) points, with coverage, number of clusters and noise share."""
    labels = np.asarray(labels)
    assigned = labels != -1
    coverage = float(assigned.mean())
    clusters = np.unique(labels[assigned])
    result: dict[str, float] = {
        "coverage": round(coverage, 4),
        "noise_share": round(1 - coverage, 4),
        "n_clusters": int(len(clusters)),
        "silhouette_assigned": np.nan,
        "davies_bouldin_assigned": np.nan,
        "calinski_harabasz_assigned": np.nan,
    }
    if len(clusters) >= 2 and assigned.sum() > len(clusters):
        x = features[assigned]
        y = labels[assigned]
        result["silhouette_assigned"] = float(silhouette_score(x, y))
        result["davies_bouldin_assigned"] = float(davies_bouldin_score(x, y))
        result["calinski_harabasz_assigned"] = float(calinski_harabasz_score(x, y))
    return result


def agreement(first: np.ndarray, second: np.ndarray) -> dict[str, float]:
    """Adjusted Rand index and normalised mutual information between two labelings."""
    return {
        "ari": round(float(adjusted_rand_score(first, second)), 4),
        "nmi": round(float(normalized_mutual_info_score(first, second)), 4),
    }


def refit_stability(
    features: np.ndarray,
    k: int,
    reference_labels: np.ndarray,
    seed: int,
    n_refits: int = 5,
    fraction: float = 0.8,
    n_init: int = 25,
) -> list[float]:
    """Refit K-Means on random subsamples, assign all customers, and return ARI to the reference."""
    rng = np.random.default_rng(seed)
    n = len(features)
    size = int(round(fraction * n))
    scores = []
    for _ in range(n_refits):
        subset = rng.choice(n, size=size, replace=False)
        model = fit_kmeans(features[subset], k, seed=int(rng.integers(0, 2**31 - 1)), n_init=n_init)
        labels = model.predict(features)
        scores.append(float(adjusted_rand_score(reference_labels, labels)))
    return scores


def seed_stability(features: np.ndarray, k: int, seeds: list[int], n_init: int = 25) -> list[float]:
    """ARI of K-Means refits with different seeds against the first seed (full data)."""
    reference = fit_kmeans(features, k, seed=seeds[0], n_init=n_init).labels_
    return [float(adjusted_rand_score(reference, fit_kmeans(features, k, seed=s, n_init=n_init).labels_)) for s in seeds[1:]]


def future_outcomes(clean: pd.DataFrame, customers: pd.Series, t0: pd.Timestamp) -> pd.DataFrame:
    """Post-T0 outcomes for each customer: repurchase flag, future orders and future net spend.

    Only transactions on or after ``t0`` are used. Customers without future purchases get
    zero values, not missing ones.
    """
    ids = customers.astype(str).reset_index(drop=True)
    future = clean.loc[(clean["invoice_ts"] >= t0) & clean["customer_id"].notna()].copy()
    future["customer_id"] = future["customer_id"].astype(str)
    future["revenue"] = future["quantity"].astype(float) * future["unit_price"].astype(float)
    purchases = future.loc[(~future["invoice"].str.startswith("C")) & (future["quantity"] > 0)]
    spend = future.groupby("customer_id")["revenue"].sum().reindex(ids).fillna(0.0).to_numpy()
    orders = purchases.groupby("customer_id")["invoice"].nunique().reindex(ids).fillna(0).to_numpy()
    return pd.DataFrame(
        {
            "customer_id": ids.to_numpy(),
            "repurchased": orders > 0,
            "future_monetary": spend,
            "future_orders": orders,
        }
    )


@dataclass
class BacktestOutput:
    table: pd.DataFrame
    migration: pd.DataFrame
    t0_names: dict[int, str]
    t1_labels: pd.Series


def temporal_backtest(
    clean: pd.DataFrame,
    *,
    t0: pd.Timestamp,
    t1: pd.Timestamp,
    transform_method: str,
    features: tuple[str, ...],
    weights: dict[str, float],
    k: int,
    seed: int,
    n_init: int,
    naming: dict[str, float],
    monetary_policy: str = "net",
) -> BacktestOutput:
    """Freeze segments at T0 using only earlier data, then measure what happened after T0.

    Segments are built with the same code path as the production model. At T1 the
    frozen T0 transform and model are applied to RFM rebuilt as of T1, which gives the
    migration matrix. Outcomes are taken from transactions on or after T0.
    """
    rfm_t0, _ = build_rfm(clean, t0, monetary_policy)
    transform = RFMTransform(transform_method, features=features, weights=weights, random_state=seed)
    x_t0 = transform.fit_transform(rfm_t0)
    model = fit_kmeans(x_t0, k, seed=seed, n_init=n_init)
    labels_t0 = model.labels_
    profile_t0 = profile_segments(rfm_t0, labels_t0)
    thresholds = population_thresholds(rfm_t0, naming)
    names_t0 = name_clusters(profile_t0, thresholds)

    outcome = future_outcomes(clean, rfm_t0["customer_id"], t0)
    total_future = float(outcome["future_monetary"].sum())
    outcome["segment"] = [names_t0[int(label)] for label in labels_t0]
    rows = []
    for name, group in outcome.groupby("segment"):
        rows.append(
            {
                "segment": name,
                "n_customers_t0": int(len(group)),
                "pct_customers_t0": round(100 * len(group) / len(outcome), 2),
                "repurchase_rate_pct": round(100 * float(group["repurchased"].mean()), 2),
                "future_orders_mean": round(float(group["future_orders"].mean()), 3),
                "future_monetary_mean": round(float(group["future_monetary"].mean()), 2),
                "future_monetary_median": round(float(group["future_monetary"].median()), 2),
                "future_revenue_share_pct": round(100 * float(group["future_monetary"].sum()) / total_future, 2) if total_future else 0.0,
            }
        )
    table = pd.DataFrame(rows).sort_values("repurchase_rate_pct", ascending=False).reset_index(drop=True)

    rfm_t1, _ = build_rfm(clean, t1, monetary_policy)
    rfm_t1 = rfm_t1[rfm_t1["customer_id"].isin(rfm_t0["customer_id"])].reset_index(drop=True)
    x_t1 = transform.transform(rfm_t1)
    labels_t1 = model.predict(x_t1)
    t0_label = pd.Series(labels_t0, index=rfm_t0["customer_id"].astype(str).to_numpy())
    t1_label = pd.Series(labels_t1, index=rfm_t1["customer_id"].astype(str).to_numpy())
    common = t0_label.index.intersection(t1_label.index)
    migration = pd.crosstab(
        pd.Series([names_t0[int(v)] for v in t0_label.loc[common]], name="T0 segment"),
        pd.Series([names_t0[int(v)] for v in t1_label.loc[common]], name="T1 segment"),
    )
    return BacktestOutput(table=table, migration=migration, t0_names=names_t0, t1_labels=t1_label)


def repurchase_separation_pp(table: pd.DataFrame) -> float:
    """Repurchase-rate gap (percentage points) between the best and worst segment in a backtest."""
    rates = table["repurchase_rate_pct"]
    return round(float(rates.max() - rates.min()), 2)


def describe_run(payload: dict[str, Any]) -> dict[str, Any]:
    """Return a stable copy of a run summary for JSON output."""
    return {key: payload[key] for key in sorted(payload)}
