"""Assemble the full sklearn preprocessing and modelling pipeline."""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.features.constants import CATEGORICAL_COLS, NUMERIC_COLS
from src.features.transformers import (
    ChargesRatioTransformer,
    ServiceCountTransformer,
    TenureGroupTransformer,
)


def build_preprocessor() -> Pipeline:
    """Build the column-transformer preprocessor.

    Numeric branch:
        1. Custom feature engineering (tenure groups, charge ratios, service count).
        2. Impute missing values with median.
        3. Standard-scale all numeric columns (original + engineered).

    Categorical branch:
        1. Impute missing with most-frequent value.
        2. One-hot encode (unknown categories are ignored at transform time).

    Returns:
        A ``Pipeline`` containing feature engineering and column transformation.
    """
    # Engineered numeric features that will be produced by our transformers
    engineered_numeric = ["charges_ratio", "avg_monthly_charges", "total_services"]
    # tenure_group is categorical
    engineered_categorical = ["tenure_group"]

    all_numeric = NUMERIC_COLS + engineered_numeric
    all_categorical = CATEGORICAL_COLS + engineered_categorical

    # ── Feature engineering step (applied to the whole dataframe first) ──
    feature_engineering = Pipeline(
        steps=[
            ("tenure_group", TenureGroupTransformer()),
            ("charges_ratio", ChargesRatioTransformer()),
            ("service_count", ServiceCountTransformer()),
        ]
    )

    # ── Per-type sub-pipelines ──
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    column_transformer = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, all_numeric),
            ("cat", categorical_pipeline, all_categorical),
        ],
        remainder="drop",
    )

    # Combine: feature engineering first, then column transformer
    preprocessor = Pipeline(
        steps=[
            ("feature_engineering", feature_engineering),
            ("column_transformer", column_transformer),
        ]
    )

    return preprocessor


def build_pipeline(model: object | None = None) -> Pipeline:
    """Build the full ML pipeline (preprocessor + optional model).

    Args:
        model: A scikit-learn compatible estimator. If ``None``, returns a
            preprocessor-only pipeline.

    Returns:
        A scikit-learn ``Pipeline`` instance.
    """
    # Engineered numeric features
    engineered_numeric = ["charges_ratio", "avg_monthly_charges", "total_services"]
    engineered_categorical = ["tenure_group"]

    all_numeric = NUMERIC_COLS + engineered_numeric
    all_categorical = CATEGORICAL_COLS + engineered_categorical

    # Feature engineering pipeline
    feature_engineering = Pipeline(
        steps=[
            ("tenure_group", TenureGroupTransformer()),
            ("charges_ratio", ChargesRatioTransformer()),
            ("service_count", ServiceCountTransformer()),
        ]
    )

    # Numeric pipeline
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    # Categorical pipeline
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    # Column transformer
    column_transformer = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, all_numeric),
            ("cat", categorical_pipeline, all_categorical),
        ],
        remainder="drop",
    )

    # Build complete pipeline
    if model is None:
        return Pipeline(
            steps=[
                ("feature_engineering", feature_engineering),
                ("column_transformer", column_transformer),
            ]
        )

    return Pipeline(
        steps=[
            ("feature_engineering", feature_engineering),
            ("column_transformer", column_transformer),
            ("model", model),
        ]
    )
