"""Data splitting: stratified train/val/test splits with persistence."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import structlog
from sklearn.model_selection import train_test_split

from src.config import settings
from src.features.constants import DROP_COLS, TARGET_COL

log = structlog.get_logger()


def create_splits(
    df: pd.DataFrame,
    output_dir: str | Path | None = None,
    test_size: float = 0.15,
    val_size: float = 0.15,
    random_state: int = 42,
) -> dict[str, tuple[pd.DataFrame, pd.Series]]:
    """Create stratified train/val/test splits and persist as Parquet.

    Args:
        df: Cleaned DataFrame with features and target column.
        output_dir: Directory to save Parquet files. Defaults to config path.
        test_size: Fraction for the test set.
        val_size: Fraction for the validation set.
        random_state: Random seed for reproducibility.

    Returns:
        Dictionary with keys ``"train"``, ``"val"``, ``"test"`` each mapping
        to an ``(X, y)`` tuple.
    """
    output_dir = Path(output_dir or settings.DATA_PROCESSED_PATH)
    output_dir.mkdir(parents=True, exist_ok=True)

    log.info("creating_splits", rows=len(df), test_size=test_size, val_size=val_size)
    
    y = df[TARGET_COL]
    X = df.drop(columns=[TARGET_COL] + DROP_COLS, errors="ignore")

    # First split: separate test set
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )

    # Second split: separate val from remaining
    relative_val_size = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=relative_val_size, stratify=y_temp, random_state=random_state
    )

    splits = {
        "train": (X_train, y_train),
        "val": (X_val, y_val),
        "test": (X_test, y_test),
    }

    # Persist each split as Parquet
    for name, (X_split, y_split) in splits.items():
        split_df = X_split.copy()
        split_df[TARGET_COL] = y_split.values
        out_path = output_dir / f"{name}.parquet"
        split_df.to_parquet(out_path, index=False)
        log.info(
            "split_saved",
            split=name,
            rows=len(split_df),
            churn_rate=round(y_split.mean(), 4),
            path=str(out_path),
        )

    log.info(
        "splits_created",
        train=len(X_train),
        val=len(X_val),
        test=len(X_test),
    )

    return splits
