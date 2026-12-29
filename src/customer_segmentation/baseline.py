"""Replay of the original repository's pipeline, used as the baseline in the ablations.

The original notebook (github.com/Behrokhsalarii/customer-segmentation-rfm-kmeans,
commit 2b37566) does the following, which this module reproduces step by step:

* drops rows without a customer ID, keeps only Quantity > 0 and Price > 0, and drops
  exact duplicates, with no audit;
* uses the timestamp of the last remaining row (not the last purchase) for Recency,
  with an integer number of days;
* clusters on 1-99% capped RFM values with StandardScaler;
* assigns names by sorting clusters on mean capped Monetary alone;
* exports capped values, not the customers' actual values.

These are reproduced for comparison only. The package never exports capped values.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

LEGACY_NAMES_BY_MONETARY_RANK = ["Champions", "Loyal Customers", "At Risk", "Lost / Low Value"]


def legacy_repo_rfm(clean_internal: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Return the repository's RFM table (Recency as an integer, no snapshot policy)."""
    frame = clean_internal.dropna(subset=["customer_id"])
    frame = frame[frame["quantity"] > 0]
    frame = frame[frame["unit_price"] > 0]
    before = len(frame)
    frame = frame.drop_duplicates()
    frame = frame.assign(total_price=frame["quantity"] * frame["unit_price"])
    snapshot = frame["invoice_ts"].max() + pd.Timedelta(days=1)
    grouped = frame.groupby("customer_id")
    table = pd.DataFrame(
        {
            "recency_days": (snapshot - grouped["invoice_ts"].max()).dt.days.astype(float),
            "frequency": grouped["invoice"].nunique().astype(float),
            "monetary": grouped["total_price"].sum().astype(float),
        }
    ).reset_index()
    table["customer_id"] = table["customer_id"].astype("string")
    info = {"rows_after_repo_filters": int(before), "snapshot": str(snapshot), "customers": int(len(table))}
    return table, info


def legacy_names_by_monetary_rank(profile: pd.DataFrame) -> dict[int, str]:
    """Name clusters by their rank on mean Monetary alone (the repository's rule)."""
    ordered = profile.sort_values("monetary_mean", ascending=False)["cluster_id"].tolist()
    names: dict[int, str] = {}
    for position, cluster in enumerate(ordered):
        names[int(cluster)] = (
            LEGACY_NAMES_BY_MONETARY_RANK[position] if position < len(LEGACY_NAMES_BY_MONETARY_RANK) else f"Cluster {position + 1}"
        )
    return names


def classic_score_segments(rfm: pd.DataFrame) -> pd.Series:
    """Classic quintile RFM scoring (E7 baseline): R, F, M scored 1-5, segments by the sum.

    Recency is scored inversely (recent = 5). The score sum maps to a rule-based
    segment: 12-15 Champions, 9-11 Potential loyalists, 6-8 Needs attention, 3-5 Lost.
    """
    r_score = pd.qcut(rfm["recency_days"].rank(method="first"), 5, labels=[5, 4, 3, 2, 1]).astype(int)
    f_score = pd.qcut(rfm["frequency"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int)
    m_score = pd.qcut(rfm["monetary"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int)
    total = r_score + f_score + m_score
    labels = pd.cut(
        total,
        bins=[2, 5, 8, 11, 15],
        labels=["Lost", "Needs attention", "Potential loyalists", "Champions"],
    )
    return labels.astype(str)
