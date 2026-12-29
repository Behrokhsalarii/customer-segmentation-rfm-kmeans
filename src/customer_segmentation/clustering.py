"""Clustering factories, the k scan, DBSCAN with a k-distance helper, and the decision log.

K-Means (k-means++, many restarts, fixed seed) is the final model. GMM and Ward
agglomerative clustering are challengers. DBSCAN is reported only with a k-distance
justification for eps and with noise-excluded metrics (see validation.py).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors

DECISION_REQUIRED_KEYS = ("chosen_k", "transform", "features", "rule_version")


class DecisionLogError(RuntimeError):
    """Raised when the decision log is missing, incomplete or inconsistent with the config."""


def fit_kmeans(features: np.ndarray, k: int, seed: int, n_init: int = 25) -> KMeans:
    return KMeans(n_clusters=k, init="k-means++", n_init=n_init, random_state=seed).fit(features)


def fit_gmm(features: np.ndarray, k: int, seed: int) -> GaussianMixture:
    return GaussianMixture(n_components=k, covariance_type="full", random_state=seed, n_init=3, max_iter=500).fit(features)


def fit_agglomerative(features: np.ndarray, k: int) -> np.ndarray:
    return AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(features)


def kdistance_curve(features: np.ndarray, min_samples: int) -> np.ndarray:
    """Sorted (ascending) distance to the min_samples-th nearest point, including the point itself."""
    neighbours = NearestNeighbors(n_neighbors=min_samples).fit(features)
    distances, _ = neighbours.kneighbors(features)
    return np.sort(distances[:, -1])


def knee_eps(curve: np.ndarray) -> float:
    """Pick eps at the point of maximum distance from the chord of the sorted k-distance curve."""
    n = len(curve)
    if n < 3:
        return float(curve[-1])
    x = np.linspace(0.0, 1.0, n)
    span = curve[-1] - curve[0]
    y = (curve - curve[0]) / span if span > 0 else np.zeros(n)
    gap = x - y
    return float(curve[int(np.argmax(gap))])


def fit_dbscan(features: np.ndarray, eps: float, min_samples: int) -> np.ndarray:
    return DBSCAN(eps=eps, min_samples=min_samples).fit_predict(features)


def scan_k(features: np.ndarray, ks: list[int], seed: int, n_init: int = 25) -> pd.DataFrame:
    """Per-k inertia, silhouette, Davies-Bouldin and Calinski-Harabasz (no noise: K-Means)."""
    rows = []
    for k in ks:
        model = fit_kmeans(features, k, seed, n_init=n_init)
        labels = model.labels_
        sizes = np.bincount(labels, minlength=k)
        rows.append(
            {
                "k": k,
                "inertia": float(model.inertia_),
                "silhouette": float(silhouette_score(features, labels)),
                "davies_bouldin": float(davies_bouldin_score(features, labels)),
                "calinski_harabasz": float(calinski_harabasz_score(features, labels)),
                "min_segment_share": float(sizes.min() / len(labels)),
                "max_segment_share": float(sizes.max() / len(labels)),
            }
        )
    return pd.DataFrame(rows)


def read_decision_log(path: str | Path) -> dict[str, Any]:
    """Parse the YAML front-matter at the top of decision_log.md."""
    target = Path(path)
    if not target.exists():
        raise DecisionLogError(f"decision log not found at {target}; train refuses to run without it")
    text = target.read_text(encoding="utf-8")
    if not text.startswith("---"):
        raise DecisionLogError("decision log must start with a YAML front-matter block")
    block = text.split("---", 2)[1]
    data = yaml.safe_load(block) or {}
    missing = [key for key in DECISION_REQUIRED_KEYS if key not in data]
    if missing:
        raise DecisionLogError(f"decision log is missing keys: {missing}")
    return data


def require_decision_log(path: str | Path, *, k: int | None, transform: str | None) -> dict[str, Any]:
    """Refuse to continue unless the log exists and matches the configured k and transform."""
    log = read_decision_log(path)
    if k is None or transform is None:
        raise DecisionLogError("clustering.k and transform must be set from the decision log before training")
    if int(log["chosen_k"]) != int(k):
        raise DecisionLogError(f"config k={k} disagrees with decision log chosen_k={log['chosen_k']}")
    if str(log["transform"]) != str(transform):
        raise DecisionLogError(f"config transform={transform} disagrees with decision log transform={log['transform']}")
    return log
