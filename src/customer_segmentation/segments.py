"""Segment profiling on actual values, and rule-based naming over all three RFM dimensions.

Names are never assigned by sorting one column. A cluster receives an archetype name
only when its median Recency, Frequency and Monetary together satisfy that
archetype's rule, using thresholds that are quantiles of the customer population.
Clusters that match no archetype, or whose best match is already taken, receive a
neutral name that describes their evidence.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

ARCHETYPE_ORDER = ("whale", "champions", "loyal", "at_risk", "lost", "recent_low_frequency")
ARCHETYPE_LABELS = {
    "whale": "High-Value One-Off Buyers",
    "champions": "Champions",
    "loyal": "Loyal Customers",
    "at_risk": "At Risk",
    "lost": "Lost / Hibernating",
    "recent_low_frequency": "Recent Low-Frequency Buyers",
}


def population_thresholds(rfm: pd.DataFrame, naming: dict[str, float]) -> dict[str, float]:
    """Quantile thresholds of the customer population used by the naming rule."""
    return {
        "R_low": float(rfm["recency_days"].quantile(naming["recency_low_quantile"])),
        "R_mid": float(rfm["recency_days"].quantile(naming["recency_mid_quantile"])),
        "R_high": float(rfm["recency_days"].quantile(naming["recency_high_quantile"])),
        "F_mid": float(rfm["frequency"].quantile(naming["frequency_mid_quantile"])),
        "F_high": float(rfm["frequency"].quantile(naming["frequency_high_quantile"])),
        "M_mid": float(rfm["monetary"].quantile(naming["monetary_mid_quantile"])),
        "M_high": float(rfm["monetary"].quantile(naming["monetary_high_quantile"])),
        "M_whale": float(rfm["monetary"].quantile(naming["whale_monetary_quantile"])),
    }


def profile_segments(rfm: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    """Actual-value profile per cluster: sizes, revenue share, mean and median R/F/M and shares."""
    frame = rfm.assign(cluster_id=np.asarray(labels, dtype=int))
    total_monetary = float(frame["monetary"].sum())
    total_customers = len(frame)
    rows = []
    for cluster, group in frame.groupby("cluster_id"):
        rows.append(
            {
                "cluster_id": int(cluster),
                "n_customers": int(len(group)),
                "pct_customers": round(100 * len(group) / total_customers, 2),
                "pct_revenue": round(100 * float(group["monetary"].sum()) / total_monetary, 2),
                "recency_mean": round(float(group["recency_days"].mean()), 1),
                "recency_median": round(float(group["recency_days"].median()), 1),
                "frequency_mean": round(float(group["frequency"].mean()), 2),
                "frequency_median": round(float(group["frequency"].median()), 1),
                "monetary_mean": round(float(group["monetary"].mean()), 2),
                "monetary_median": round(float(group["monetary"].median()), 2),
                "pct_frequency_eq_1": round(100 * float((group["frequency"] == 1).mean()), 2),
                "pct_recency_gt_180": round(100 * float((group["recency_days"] > 180).mean()), 2),
                "tenure_days_median": round(float(group["tenure_days"].median()), 1),
                "avg_basket_median": round(float(group["avg_basket"].median()), 2),
                "top_country": str(group["country"].mode().iloc[0]),
            }
        )
    return pd.DataFrame(rows).sort_values("cluster_id").reset_index(drop=True)


def _archetype_match(row: pd.Series, t: dict[str, float]) -> dict[str, bool]:
    r, f, m = row["recency_median"], row["frequency_median"], row["monetary_median"]
    return {
        "whale": f <= 1 and m >= t["M_whale"],
        "champions": r <= t["R_low"] and f >= t["F_high"] and m >= t["M_high"],
        "loyal": f >= t["F_mid"] and r <= t["R_mid"] and m >= t["M_mid"],
        "at_risk": r >= t["R_high"] and f >= t["F_mid"],
        "lost": r >= t["R_high"] and f < t["F_mid"] and m < t["M_mid"],
        "recent_low_frequency": r <= t["R_low"] and f < t["F_mid"],
    }


def _evidence(row: pd.Series, t: dict[str, float]) -> str:
    return (
        f"median R={row['recency_median']:.0f}d (P25 {t['R_low']:.0f}d, P75 {t['R_high']:.0f}d); "
        f"median F={row['frequency_median']:.0f} (P50 {t['F_mid']:.0f}, P75 {t['F_high']:.0f}); "
        f"median M={row['monetary_median']:.0f} (P50 {t['M_mid']:.0f}, P75 {t['M_high']:.0f}, "
        f"P75 whale threshold {t['M_whale']:.0f})"
    )


def name_clusters(profile: pd.DataFrame, thresholds: dict[str, float]) -> dict[int, str]:
    """Return {cluster_id: segment name} using the all-dimensions rule."""
    names: dict[int, str] = {}
    evidence: dict[int, str] = {}
    unassigned = {int(row["cluster_id"]): row for _, row in profile.iterrows()}
    taken: set[str] = set()
    for archetype in ARCHETYPE_ORDER:
        candidates = [cid for cid, row in unassigned.items() if _archetype_match(row, thresholds)[archetype]]
        if not candidates or archetype in taken:
            continue
        best = max(candidates, key=lambda cid: float(unassigned[cid]["monetary_median"]))
        label = ARCHETYPE_LABELS[archetype]
        names[best] = label
        evidence[best] = f"{label}: {_evidence(unassigned[best], thresholds)}"
        taken.add(archetype)
        del unassigned[best]
    for position, cid in enumerate(sorted(unassigned)):
        row = unassigned[cid]
        recency = "recent" if row["recency_median"] <= thresholds["R_mid"] else "lapsed"
        frequency = "frequent" if row["frequency_median"] >= thresholds["F_mid"] else "infrequent"
        value = "high-value" if row["monetary_median"] >= thresholds["M_mid"] else "low-value"
        letter = chr(ord("A") + position)
        names[cid] = f"Cluster {letter} - {recency}, {frequency}, {value}"
        evidence[cid] = f"neutral name (no archetype fits): {_evidence(row, thresholds)}"
    return {cid: names[cid] for cid in sorted(names)}


def naming_evidence(profile: pd.DataFrame, thresholds: dict[str, float]) -> dict[int, str]:
    """Evidence string for each cluster, as printed in the report and the decision log."""
    out: dict[int, str] = {}
    names = name_clusters(profile, thresholds)
    for _, row in profile.iterrows():
        cid = int(row["cluster_id"])
        out[cid] = f"{names[cid]} | {_evidence(row, thresholds)}"
    return out


def violation_counts(profile: pd.DataFrame, names: dict[int, str]) -> dict[str, Any]:
    """Share of each named segment's members that contradict the segment name (E9 audit)."""
    named = profile.assign(name=profile["cluster_id"].map(names))
    champions = named.loc[named["name"] == ARCHETYPE_LABELS["champions"]]
    members = int(champions["n_customers"].sum())

    def weighted(column: str) -> float:
        if members == 0:
            return 0.0
        return round(float((champions[column] * champions["n_customers"]).sum() / members), 2)

    return {
        "champions_clusters": int(len(champions)),
        "champions_members": members,
        "champions_members_with_frequency_1_pct": weighted("pct_frequency_eq_1"),
        "champions_members_recency_gt_180_pct": weighted("pct_recency_gt_180"),
    }
