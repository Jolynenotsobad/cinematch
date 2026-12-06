"""Download MovieLens 100K into data/raw (the dataset is never committed to Git).

Usage:  python -m src.download_data
"""
import io
import zipfile

import requests

from . import config


def download_ml100k(force: bool = False) -> None:
    """Download and extract ml-100k.zip into data/raw/ml-100k."""
    if (config.ML100K_DIR / "u.data").exists() and not force:
        print("MovieLens 100K already present.")
        return
    config.DATA_RAW.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {config.ML100K_URL} ...")
    response = requests.get(config.ML100K_URL, timeout=60)
    response.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        archive.extractall(config.DATA_RAW)
    print(f"Extracted to {config.ML100K_DIR}")


if __name__ == "__main__":
    download_ml100k()
