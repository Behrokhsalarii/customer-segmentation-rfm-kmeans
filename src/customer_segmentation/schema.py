"""Canonical transaction schema, column adapters and data-contract validation.

The internal schema uses snake_case names. Two external profiles map onto it:

* ``uci``      - the column names of the UCI Online Retail file (InvoiceNo, UnitPrice, ...).
* ``renamed``  - the names used by the original repository's private copy
                 (Invoice, Price, "Customer ID"), kept so that the legacy baseline
                 can be replayed on the same data.

Identifiers are always strings. Customer IDs are never cast to integers because
some retailers use alphanumeric identifiers.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

UCI_COLUMNS: dict[str, str] = {
    "InvoiceNo": "invoice",
    "StockCode": "stock_code",
    "Description": "description",
    "Quantity": "quantity",
    "InvoiceDate": "invoice_ts",
    "UnitPrice": "unit_price",
    "CustomerID": "customer_id",
    "Country": "country",
}

RENAMED_COLUMNS: dict[str, str] = {
    "Invoice": "invoice",
    "StockCode": "stock_code",
    "Description": "description",
    "Quantity": "quantity",
    "InvoiceDate": "invoice_ts",
    "Price": "unit_price",
    "Customer ID": "customer_id",
    "Country": "country",
}

PROFILES: dict[str, dict[str, str]] = {"uci": UCI_COLUMNS, "renamed": RENAMED_COLUMNS}

INTERNAL_COLUMNS: tuple[str, ...] = (
    "invoice",
    "stock_code",
    "description",
    "quantity",
    "invoice_ts",
    "unit_price",
    "customer_id",
    "country",
)

REQUIRED_NON_NULL: tuple[str, ...] = ("invoice", "stock_code", "quantity", "invoice_ts", "unit_price", "country")


class ContractError(ValueError):
    """Raised when an input file breaks the data contract. Never silently coerced."""


def read_raw(path: str | Path, *, csv_encoding: str = "utf-8") -> pd.DataFrame:
    """Read a transaction file as untyped values; typing happens in :func:`standardize`."""
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"transaction file not found: {source} (see data/README.md)")
    if source.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(source, dtype=object)
    if source.suffix.lower() == ".csv":
        return pd.read_csv(source, dtype=object, encoding=csv_encoding)
    raise ContractError(f"unsupported file type: {source.suffix}")


def normalize_customer_id(values: pd.Series) -> pd.Series:
    """Return customer IDs as strings. Integral floats such as 17850.0 become '17850'."""

    def convert(value: Any) -> Any:
        if value is None or (not isinstance(value, str) and pd.isna(value)):
            return pd.NA
        if isinstance(value, (bool, np.bool_)):
            raise ContractError(f"boolean customer id is not allowed: {value!r}")
        if isinstance(value, (int, np.integer)):
            return str(int(value))
        if isinstance(value, (float, np.floating)):
            if not float(value).is_integer():
                raise ContractError(f"non-integral customer id: {value!r}")
            return str(int(value))
        text = str(value).strip()
        if text.endswith(".0") and text[:-2].isdigit():
            text = text[:-2]
        return text if text else pd.NA

    return values.map(convert).astype("string")


def _strict_int(values: pd.Series, name: str) -> pd.Series:
    numeric = pd.to_numeric(values, errors="raise")
    array = numeric.to_numpy(dtype=float)
    if not np.all(np.isfinite(array)):
        raise ContractError(f"{name} contains missing or non-finite values")
    if not np.all(array == np.floor(array)):
        raise ContractError(f"{name} contains non-integral values")
    return pd.Series(array.astype("int64"), index=values.index)


def _strict_float(values: pd.Series, name: str) -> pd.Series:
    numeric = pd.to_numeric(values, errors="raise").astype("float64")
    if not np.all(np.isfinite(numeric.to_numpy())):
        raise ContractError(f"{name} contains missing or non-finite values")
    return numeric


def _strict_datetime(values: pd.Series, name: str) -> pd.Series:
    parsed = pd.to_datetime(values, errors="raise")
    if parsed.isna().any():
        raise ContractError(f"{name} contains unparseable timestamps")
    return parsed


def _strict_text(values: pd.Series, name: str) -> pd.Series:
    text = values.map(lambda v: pd.NA if v is None or (not isinstance(v, str) and pd.isna(v)) else str(v).strip())
    text = text.astype("string")
    if text.isna().any() or (text == "").any():
        raise ContractError(f"{name} contains empty values")
    return text


def standardize(raw: pd.DataFrame, profile: str = "uci") -> pd.DataFrame:
    """Map a raw frame onto the internal schema and type every column strictly."""
    if profile not in PROFILES:
        raise ContractError(f"unknown schema profile: {profile}")
    mapping = PROFILES[profile]
    missing = [column for column in mapping if column not in raw.columns]
    if missing:
        raise ContractError(f"profile '{profile}' expects columns {missing}; found {list(raw.columns)}")
    frame = raw[list(mapping)].rename(columns=mapping).copy()
    frame["invoice"] = _strict_text(frame["invoice"], "invoice")
    frame["stock_code"] = _strict_text(frame["stock_code"], "stock_code")
    frame["description"] = (
        frame["description"]
        .map(lambda v: pd.NA if v is None or (not isinstance(v, str) and pd.isna(v)) else str(v).strip())
        .astype("string")
    )
    frame["quantity"] = _strict_int(frame["quantity"], "quantity")
    frame["unit_price"] = _strict_float(frame["unit_price"], "unit_price")
    frame["invoice_ts"] = _strict_datetime(frame["invoice_ts"], "invoice_ts")
    frame["customer_id"] = normalize_customer_id(frame["customer_id"])
    frame["country"] = _strict_text(frame["country"], "country")
    for column in REQUIRED_NON_NULL:
        if frame[column].isna().any():
            raise ContractError(f"required column '{column}' has missing values")
    return frame[list(INTERNAL_COLUMNS)].reset_index(drop=True)


def check_contract(frame: pd.DataFrame, expected_rows: int | None = None) -> dict[str, Any]:
    """Return the data-contract facts and raise if the row count is not the expected one."""
    if list(frame.columns) != list(INTERNAL_COLUMNS):
        raise ContractError("frame does not follow the internal schema")
    if expected_rows is not None and len(frame) != expected_rows:
        raise ContractError(f"expected {expected_rows} rows, found {len(frame)}; wrong file?")
    return {
        "rows": int(len(frame)),
        "invoices": int(frame["invoice"].nunique()),
        "customers_non_null": int(frame["customer_id"].nunique()),
        "first_timestamp": str(frame["invoice_ts"].min()),
        "last_timestamp": str(frame["invoice_ts"].max()),
        "countries": int(frame["country"].nunique()),
    }
