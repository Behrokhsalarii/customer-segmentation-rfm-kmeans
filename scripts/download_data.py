"""Download the UCI Online Retail file, verify SHA-256, and extract it to data/raw/.

The archive has one member, "Online Retail.xlsx". Both hashes are checked; a mismatch
stops the script and nothing is extracted. Source: UCI dataset 352, CC BY 4.0,
DOI 10.24432/C5BW33. Run from the repository root::

    python scripts/download_data.py
"""

from __future__ import annotations

import hashlib
import sys
import urllib.request
import zipfile
from pathlib import Path

URL = "https://archive.ics.uci.edu/static/public/352/online+retail.zip"
ZIP_NAME = "online_retail.zip"
ZIP_SHA256 = "f5385cbb54bbebf7196389109c6b0621faab0c304e3702548165e71c84aede8b"
MEMBER = "Online Retail.xlsx"
XLSX_SHA256 = "43465a06f2ccf7c8b5bd2892bc7defb52f97487934fe93b16ae4c3936424676d"
RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    archive = RAW_DIR / ZIP_NAME
    if not archive.exists() or sha256(archive) != ZIP_SHA256:
        print(f"downloading {URL}")
        with urllib.request.urlopen(URL, timeout=120) as response, archive.open("wb") as handle:  # noqa: S310 - fixed HTTPS URL
            handle.write(response.read())
    if sha256(archive) != ZIP_SHA256:
        print(f"SHA-256 mismatch for {archive}; refusing to extract", file=sys.stderr)
        return 1
    with zipfile.ZipFile(archive) as bundle:
        names = bundle.namelist()
        if names != [MEMBER]:
            print(f"unexpected archive members: {names}", file=sys.stderr)
            return 1
        bundle.extract(MEMBER, RAW_DIR)
    xlsx = RAW_DIR / MEMBER
    if sha256(xlsx) != XLSX_SHA256:
        print(f"SHA-256 mismatch for {xlsx}", file=sys.stderr)
        return 1
    print(f"OK {xlsx} sha256={XLSX_SHA256}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
