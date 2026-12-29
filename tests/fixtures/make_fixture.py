"""Build the hand-written transaction fixture (UCI column layout).

Every row is listed explicitly; nothing is random. Run once from the repository root:
    python tests/fixtures/make_fixture.py
Expected output: tests/fixtures/transactions_fixture.csv (committed).

Customers
  1001-1006    loyal: 10 invoices each, Jan to early Dec 2011, recent last purchase
  2001-2005    occasional: 3-4 invoices, last purchase Jun to Sep 2011
  3001-3004    lapsed: 1-2 invoices in Jan to Mar 2011
  9999         one-off whale: one invoice on 2011-12-05, Quantity 500 x 20.00
Noise rows that the cleaning policy must handle
  a blank CustomerID line, an exact duplicate line, a cancellation invoice (C...),
  a POST (postage) stock code, and a zero-price line.
"""

from __future__ import annotations

import csv
from pathlib import Path

HEADER = ["InvoiceNo", "StockCode", "Description", "Quantity", "InvoiceDate", "UnitPrice", "CustomerID", "Country"]
COUNTRY = "United Kingdom"


def build() -> list[list[str]]:
    rows: list[list[str]] = []
    invoice = 536000

    def add(customer: str, date: str, quantity: int, price: float, code: str = "85123A", prefix: str = "", country: str = COUNTRY) -> None:
        nonlocal invoice
        invoice += 1
        rows.append([f"{prefix}{invoice}", code, "ITEM", str(quantity), date, f"{price:.2f}", customer, country])

    loyal_dates = [
        "2011-01-10 09:00",
        "2011-02-14 10:30",
        "2011-03-21 11:00",
        "2011-04-18 12:15",
        "2011-05-23 13:00",
        "2011-06-27 14:45",
        "2011-08-01 09:30",
        "2011-09-12 10:10",
        "2011-10-17 15:20",
        "2011-12-01 08:45",
    ]
    for index in range(6):
        customer = str(1001 + index)
        for step, date in enumerate(loyal_dates):
            add(customer, date, 12 + index * 2 + step % 3, 3.5 + 0.2 * index)

    occasional = [
        ("2001", ["2011-02-03 10:00", "2011-04-08 09:00", "2011-06-15 11:30"]),
        ("2002", ["2011-03-01 13:00", "2011-05-05 14:00", "2011-07-20 15:00", "2011-09-02 10:00"]),
        ("2003", ["2011-01-25 08:00", "2011-06-01 12:00", "2011-08-17 16:00"]),
        ("2004", ["2011-04-11 09:15", "2011-07-04 11:00", "2011-09-19 13:30"]),
        ("2005", ["2011-02-20 10:45", "2011-05-30 15:10", "2011-08-30 09:50", "2011-09-20 12:00"]),
    ]
    for index, (customer, dates) in enumerate(occasional):
        for date in dates:
            add(customer, date, 6 + index, 2.5 + 0.3 * index)

    lapsed = [
        ("3001", ["2011-01-05 10:00"]),
        ("3002", ["2011-02-07 11:00", "2011-03-02 12:00"]),
        ("3003", ["2011-01-19 09:00"]),
        ("3004", ["2011-03-15 14:00"]),
    ]
    for customer, dates in lapsed:
        for date in dates:
            add(customer, date, 2, 1.9)

    add("9999", "2011-12-05 16:00", 500, 20.00)

    # Noise rows.
    add("", "2011-11-03 10:00", 3, 2.0)  # missing CustomerID: excluded
    duplicate = list(rows[0])
    rows.append(duplicate)  # exact duplicate of the first C1001 line
    add("1002", "2011-11-25 12:00", -5, 4.0, prefix="C")  # cancellation: kept as a negative line under net
    add("2001", "2011-06-01 10:00", 1, 18.00, code="POST")  # non-product stock code: excluded
    add("3002", "2011-02-28 09:00", 4, 0.0)  # zero price: excluded
    return rows


def main() -> None:
    target = Path(__file__).with_name("transactions_fixture.csv")
    rows = build()
    with target.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(HEADER)
        writer.writerows(rows)
    print(f"wrote {target} with {len(rows)} data rows")


if __name__ == "__main__":
    main()
