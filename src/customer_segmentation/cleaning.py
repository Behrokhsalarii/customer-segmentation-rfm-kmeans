"""Policy-driven cleaning. Every rule that removes rows is audited, never silent.

Each step reports: rows affected, share of rows, gross revenue affected (positive
line value), share of gross revenue, net revenue affected (signed), and distinct
customers affected. The audit is written to ``reports/cleaning_audit.csv``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from customer_segmentation.schema import INTERNAL_COLUMNS

AUDIT_COLUMNS = [
    "step",
    "rule",
    "action",
    "rows_affected",
    "pct_rows",
    "gross_revenue_affected",
    "pct_gross_revenue",
    "net_revenue_affected",
    "customers_affected",
]


@dataclass(frozen=True)
class CleaningPolicy:
    """Declared cleaning policy. Values mirror the ``cleaning`` section of the config."""

    exact_duplicates: str = "drop"
    non_positive_price: str = "exclude"
    non_product_stock_codes: tuple[str, ...] = ()
    non_product_stock_code_prefixes: tuple[str, ...] = ()
    returns: str = "net"

    @classmethod
    def from_config(cls, section: dict[str, Any]) -> CleaningPolicy:
        if section["exact_duplicates"] not in ("drop", "keep"):
            raise ValueError("cleaning.exact_duplicates must be drop or keep")
        if section["non_positive_price"] != "exclude":
            raise ValueError("cleaning.non_positive_price must be exclude")
        return cls(
            exact_duplicates=section["exact_duplicates"],
            non_positive_price=section["non_positive_price"],
            non_product_stock_codes=tuple(section["non_product_stock_codes"]),
            non_product_stock_code_prefixes=tuple(section["non_product_stock_code_prefixes"]),
            returns=section["returns"],
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "exact_duplicates": self.exact_duplicates,
            "non_positive_price": self.non_positive_price,
            "non_product_stock_codes": list(self.non_product_stock_codes),
            "non_product_stock_code_prefixes": list(self.non_product_stock_code_prefixes),
            "returns": self.returns,
        }


@dataclass
class CleaningResult:
    clean: pd.DataFrame
    audit: pd.DataFrame
    funnel: dict[str, int] = field(default_factory=dict)


def _is_cancellation(frame: pd.DataFrame) -> pd.Series:
    return frame["invoice"].str.startswith("C")


def clean_transactions(frame: pd.DataFrame, policy: CleaningPolicy) -> CleaningResult:
    """Apply the removal rules in a fixed order and audit each one.

    Order: missing customer ID, exact duplicates, non-positive price, non-product
    stock codes. Returns and cancellations are never removed under the ``net``
    policy; they are kept and recorded as informational rows, because they
    reduce Monetary.
    """
    if list(frame.columns) != list(INTERNAL_COLUMNS):
        raise ValueError("clean_transactions expects the internal schema")
    total_rows = len(frame)
    gross_total = (frame["quantity"] * frame["unit_price"]).clip(lower=0).sum()
    rows: list[dict[str, Any]] = []
    current = frame.reset_index(drop=True)

    def record(rule: str, action: str, mask: pd.Series, source: pd.DataFrame) -> None:
        revenue = (source["quantity"] * source["unit_price"])[mask]
        gross = revenue.clip(lower=0).sum()
        rows.append(
            {
                "step": len(rows) + 1,
                "rule": rule,
                "action": action,
                "rows_affected": int(mask.sum()),
                "pct_rows": round(100 * mask.sum() / total_rows, 4),
                "gross_revenue_affected": round(float(gross), 2),
                "pct_gross_revenue": round(100 * float(gross) / float(gross_total), 4) if gross_total else 0.0,
                "net_revenue_affected": round(float(revenue.sum()), 2),
                "customers_affected": int(source.loc[mask, "customer_id"].dropna().nunique()),
            }
        )

    funnel: dict[str, int] = {"input_rows": total_rows}

    # 1. Missing customer ID: excluded from RFM, revenue share reported.
    mask = current["customer_id"].isna()
    record("missing_customer_id", "exclude_from_rfm", mask, current)
    current = current[~mask].reset_index(drop=True)
    funnel["after_missing_customer_id"] = len(current)

    # 2. Exact duplicate lines (all columns identical), first occurrence kept.
    if policy.exact_duplicates == "drop":
        mask = current.duplicated(keep="first")
        record("exact_duplicates", "drop", mask, current)
        current = current[~mask].reset_index(drop=True)
    funnel["after_exact_duplicates"] = len(current)

    # 3. Zero or negative unit price: not a sale; excluded from Monetary and Frequency.
    mask = current["unit_price"] <= 0
    record("non_positive_price", "exclude", mask, current)
    current = current[~mask].reset_index(drop=True)
    funnel["after_non_positive_price"] = len(current)

    # 4. Non-product stock codes (postage, fees, bank charges, samples, gift vouchers).
    codes = set(policy.non_product_stock_codes)
    mask = current["stock_code"].isin(codes)
    if policy.non_product_stock_code_prefixes:
        mask = mask | current["stock_code"].str.startswith(policy.non_product_stock_code_prefixes)
    record("non_product_stock_codes", "exclude", mask, current)
    current = current[~mask].reset_index(drop=True)
    funnel["after_non_product_stock_codes"] = len(current)

    # Informational rows: kept, but reported because they change Monetary.
    cancel = _is_cancellation(current)
    record("cancellation_invoice_lines", "retained_net" if policy.returns == "net" else "retained_excluded_from_monetary", cancel, current)
    returns_mask = (current["quantity"] < 0) & ~cancel
    record(
        "negative_quantity_non_cancellation_lines",
        "retained_net" if policy.returns == "net" else "retained_excluded_from_monetary",
        returns_mask,
        current,
    )

    audit = pd.DataFrame(rows, columns=AUDIT_COLUMNS)
    removed = int(audit.loc[audit["action"].str.startswith(("exclude", "drop")), "rows_affected"].sum())
    funnel["removed_rows"] = removed
    funnel["final_rows"] = len(current)
    if total_rows - removed != len(current):
        raise AssertionError("cleaning funnel does not reconcile")
    return CleaningResult(clean=current, audit=audit, funnel=funnel)
