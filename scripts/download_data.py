"""Download the Telco Customer Churn dataset."""

from __future__ import annotations

import sys
from pathlib import Path

import structlog

log = structlog.get_logger()

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import settings

KAGGLE_DATASET = "blastchar/telco-customer-churn"
FILENAME = "WA_Fn-UseC_-Telco-Customer-Churn.csv"


def download_data() -> Path:
    """Download the Telco Customer Churn dataset from Kaggle.

    Requires the ``kaggle`` Python package and a valid ``~/.kaggle/kaggle.json``
    API token.  Falls back to a direct URL if the Kaggle CLI is unavailable.

    Returns:
        Path to the downloaded CSV file.
    """
    output_dir = Path(settings.DATA_RAW_PATH)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / FILENAME

    if output_path.exists():
        log.info("dataset_already_exists", path=str(output_path))
        return output_path

    try:
        from kaggle.api.kaggle_api_extended import KaggleApi

        log.info("downloading_from_kaggle", dataset=KAGGLE_DATASET)
        api = KaggleApi()
        api.authenticate()
        api.dataset_download_files(KAGGLE_DATASET, path=str(output_dir), unzip=True)
        log.info("download_complete", path=str(output_path))
    except ImportError:
        log.warning(
            "kaggle_not_installed",
            message="Install kaggle package: pip install kaggle. "
            "Then place your API token at ~/.kaggle/kaggle.json. "
            f"Alternatively, download manually from https://www.kaggle.com/datasets/{KAGGLE_DATASET} "
            f"and place the CSV at {output_path}",
        )
        raise SystemExit(1)

    return output_path

def download_data_from_kagglehub():
    """Download the Telco Customer Churn dataset from KaggleHub."""
    import kagglehub

    output_dir = Path(settings.DATA_RAW_PATH)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / FILENAME

    if output_path.exists():
        log.info("dataset_already_exists", path=str(output_path))
        return output_path

    log.info("downloading_from_kagglehub", dataset=KAGGLE_DATASET)
    kagglehub.dataset_download(KAGGLE_DATASET, path=str(output_dir))
    # log.info("download_complete", path=str(output_path))

    return output_path


if __name__ == "__main__":
    download_data_from_kagglehub()
