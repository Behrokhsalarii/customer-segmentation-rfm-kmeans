# Data

The transaction file is **not committed**. Download it with:

```bash
python scripts/download_data.py
```

The script fetches the UCI archive, checks the archive SHA-256 and the extracted
`Online Retail.xlsx` SHA-256 (`43465a06…4676d`), and writes into `data/raw/`.
Nothing is extracted when a hash does not match.

- Source: UCI Machine Learning Repository, dataset 352 "Online Retail" (Daqing Chen).
- DOI: 10.24432/C5BW33. Licence: CC BY 4.0. Cite as in `CITATION.cff`.
- Rows: 541,909 (one sheet). Period 2010-12-01 to 2011-12-09. 38 countries.
- The UCI page says "Has Missing Values? No". This is wrong for this file: 135,080 rows
  (24.9%) have no CustomerID. The cleaning audit (`reports/cleaning_audit.csv`) counts them.

`data/processed/` is reserved for derived tables and is ignored by git.
