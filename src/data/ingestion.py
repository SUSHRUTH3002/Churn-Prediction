"""Data ingestion: load raw CSV, validate schema, and clean."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import structlog

from src.exceptions import DataValidationError
from src.features.constants import EXPECTED_COLS, TARGET_COL

log = structlog.get_logger()


def load_raw_data(path: str | Path) -> pd.DataFrame:
    """Load the raw Telco Customer Churn CSV and perform basic cleaning.

    Args:
        path: Path to the raw CSV file.

    Returns:
        Cleaned DataFrame with validated schema.

    Raises:
        DataValidationError: If expected columns are missing from the CSV.
        FileNotFoundError: If the CSV file does not exist.
    """
    path = Path(path)
    log.info("loading_raw_data", path=str(path))

    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")

    df = pd.read_csv(path)
    log.info("csv_loaded", rows=len(df), columns=len(df.columns))
    
    # Validate expected columns
    missing = set(EXPECTED_COLS) - set(df.columns)
    if missing:
        raise DataValidationError(
            f"Missing expected columns: {sorted(missing)}. "
            f"Got columns: {sorted(df.columns.tolist())}"
        )

    # Coerce TotalCharges to float (contains spaces that should be NaN)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    # Encode target: "Yes" -> 1, "No" -> 0
    df[TARGET_COL] = df[TARGET_COL].map({"Yes": 1, "No": 0})
    if df[TARGET_COL].isna().any():
        raise DataValidationError(
            "Churn column contains unexpected values (not 'Yes' or 'No')."
        )
    df[TARGET_COL] = df[TARGET_COL].astype(int)

    null_counts = df.isnull().sum()
    nulls_present = null_counts[null_counts > 0]

    log.info(
        "raw_data_loaded",
        rows=len(df),
        churn_rate=round(df[TARGET_COL].mean(), 4),
        null_columns=nulls_present.to_dict() if len(nulls_present) > 0 else {},
    )

    return df
