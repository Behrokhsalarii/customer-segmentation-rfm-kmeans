"""RFM feature engineering with an explicit snapshot and a declared monetary policy.

Definitions (all computed using only lines strictly before the snapshot):

* Recency (days): snapshot minus the timestamp of the last purchase line, in
  fractional days (no integer truncation of same-day purchases).
* Frequency: number of distinct purchase invoices. Cancellation invoices (InvoiceNo
  starting with "C") and lines with non-positive quantity are not purchases.
* Monetary: sum of quantity x unit price. Under the ``net`` policy the returns and
  cancellations reduce Monetary; under ``gross`` only purchase lines count.
* Tenure (days): snapshot minus the first purchase.
* Average basket: Monetary / Frequency.
* Orders per month: Frequency / max(tenure in months, 1).

Customers with no purchase before the snapshot, or with non-positive net Monetary,
are not in the clustering universe. Their number is returned, so it is reported.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

RFM_COLUMNS = ["customer_id", "recency_days", "frequency", "monetary"]
ALL_FEATURE_COLUMNS = [
    "customer_id",
    "recency_days",
    "frequency",
    "monetary",
    "tenure_days",
    "avg_basket",
    "orders_per_month",
    "first_purchase",
    "last_purchase",
    "country",
]


def resolve_snapshot(clean: pd.DataFrame, spec: str | None, offset_days: int = 1) -> pd.Timestamp:
    """Return the snapshot timestamp: an explicit date, or the last transaction day plus offset."""
    if spec in (None, "auto"):
        last_day = clean["invoice_ts"].max().floor("D")
        return last_day + pd.Timedelta(days=offset_days)
    return pd.Timestamp(spec)


def build_rfm(
    clean: pd.DataFrame,
    snapshot: pd.Timestamp,
    monetary_policy: str = "net",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build the customer-level table as of ``snapshot``. Returns (table, exclusions)."""
    if monetary_policy not in ("net", "gross"):
        raise ValueError("monetary_policy must be 'net' or 'gross'")
    lines = clean.loc[(clean["invoice_ts"] < snapshot) & clean["customer_id"].notna()].copy()
    lines["revenue"] = lines["quantity"].astype(float) * lines["unit_price"].astype(float)
    is_purchase = (~lines["invoice"].str.startswith("C")) & (lines["quantity"] > 0)
    purchases = lines.loc[is_purchase]

    universe_all = lines["customer_id"].dropna().unique()
    purchasers = purchases["customer_id"].unique()
    money_lines = lines if monetary_policy == "net" else purchases
    monetary = money_lines.groupby("customer_id")["revenue"].sum()
    grouped = purchases.groupby("customer_id")
    table = pd.DataFrame(
        {
            "monetary": monetary,
            "frequency": grouped["invoice"].nunique(),
            "last_purchase": grouped["invoice_ts"].max(),
            "first_purchase": grouped["invoice_ts"].min(),
            "country": grouped["country"].first(),
        }
    )
    no_purchase = int(len(set(universe_all) - set(purchasers)))
    table = table.dropna(subset=["frequency"])
    non_positive = table["monetary"] <= 0
    excluded_non_positive = int(non_positive.sum())
    table = table.loc[~non_positive]

    table = table.reset_index()
    table["recency_days"] = (snapshot - table["last_purchase"]) / pd.Timedelta(days=1)
    table["tenure_days"] = (snapshot - table["first_purchase"]) / pd.Timedelta(days=1)
    table["avg_basket"] = table["monetary"] / table["frequency"]
    table["orders_per_month"] = table["frequency"] / np.maximum(table["tenure_days"] / 30.4375, 1.0)
    table["customer_id"] = table["customer_id"].astype("string")
    table = table[ALL_FEATURE_COLUMNS].sort_values("customer_id").reset_index(drop=True)
    exclusions = {
        "customers_in_data_before_snapshot": int(len(universe_all)),
        "no_purchase_before_snapshot": no_purchase,
        "non_positive_net_monetary": excluded_non_positive,
        "clustering_universe": int(len(table)),
        "snapshot": str(snapshot),
        "monetary_policy": monetary_policy,
    }
    return table, exclusions
