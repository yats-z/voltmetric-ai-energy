"""Download the official UCI Steel Industry Energy Consumption dataset (ID: 851)."""

from __future__ import annotations

import io
import urllib.request
import zipfile
from pathlib import Path

from src.config import DATA_RAW_DIR, RAW_CSV_PATH, UCI_ZIP_URL


def download_uci_steel_dataset(force: bool = False) -> Path:
    """Download and extract Steel_industry_data.csv from the official UCI repository."""
    DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)
    if RAW_CSV_PATH.exists() and not force:
        print(f"[INFO] Dataset already exists: {RAW_CSV_PATH}")
        return RAW_CSV_PATH

    print(f"[INFO] Downloading UCI Steel Industry dataset from {UCI_ZIP_URL} ...")
    req = urllib.request.Request(
        UCI_ZIP_URL,
        headers={"User-Agent": "VoltMetric-AI-Research/1.0"},
    )
    with urllib.request.urlopen(req, timeout=60) as response:
        zip_bytes = response.read()

    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        csv_members = [m for m in zf.namelist() if m.lower().endswith(".csv")]
        if not csv_members:
            raise RuntimeError(f"No CSV file found inside downloaded UCI archive: {zf.namelist()}")
        target_member = csv_members[0]
        with zf.open(target_member) as src, RAW_CSV_PATH.open("wb") as dst:
            dst.write(src.read())

    size_mb = RAW_CSV_PATH.stat().st_size / (1024 * 1024)
    print(f"[OK] Saved official UCI dataset to {RAW_CSV_PATH} ({size_mb:.2f} MB)")
    return RAW_CSV_PATH


if __name__ == "__main__":
    download_uci_steel_dataset()
