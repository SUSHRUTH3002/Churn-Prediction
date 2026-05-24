"""Custom sklearn transformers for feature engineering."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from src.features.constants import SERVICE_COLS


class TenureGroupTransformer(BaseEstimator, TransformerMixin):
    """Bin tenure (in months) into human-readable year groups.

    Creates a ``tenure_group`` column with values:
    ``"0-1yr"``, ``"1-2yr"``, ``"2-3yr"``, ``"3-4yr"``, ``"4-5yr"``, ``"5+yr"``.
    """

    BINS: list[int] = [0, 12, 24, 36, 48, 60, np.inf]
    LABELS: list[str] = ["0-1yr", "1-2yr", "2-3yr", "3-4yr", "4-5yr", "5+yr"]

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> TenureGroupTransformer:
        """No-op fit — stateless transformer.

        Args:
            X: Input DataFrame.
            y: Ignored.

        Returns:
            self
        """
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Add ``tenure_group`` column based on binned tenure.

        Args:
            X: DataFrame containing a ``tenure`` column.

        Returns:
            DataFrame with the new ``tenure_group`` column appended.
        """
        X = X.copy()
        X["tenure_group"] = pd.cut(
            X["tenure"],
            bins=self.BINS,
            labels=self.LABELS,
            right=True,
            include_lowest=True,
        ).astype(str)
        return X


class ChargesRatioTransformer(BaseEstimator, TransformerMixin):
    """Create ratio features from charges and tenure columns.

    New columns:
    - ``charges_ratio``: ``MonthlyCharges / (TotalCharges + 1)``
    - ``avg_monthly_charges``: ``TotalCharges / (tenure + 1)``
    """

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> ChargesRatioTransformer:
        """No-op fit — stateless transformer.

        Args:
            X: Input DataFrame.
            y: Ignored.

        Returns:
            self
        """
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Add charge ratio features.

        Args:
            X: DataFrame with ``MonthlyCharges``, ``TotalCharges``, and ``tenure``.

        Returns:
            DataFrame with ``charges_ratio`` and ``avg_monthly_charges`` appended.
        """
        X = X.copy()
        total_charges = X["TotalCharges"].fillna(0)
        X["charges_ratio"] = X["MonthlyCharges"] / (total_charges + 1)
        X["avg_monthly_charges"] = total_charges / (X["tenure"] + 1)
        return X


class ServiceCountTransformer(BaseEstimator, TransformerMixin):
    """Count the number of active services per customer.

    A service is considered active when its column value is ``"Yes"``.

    Creates a ``total_services`` column.
    """

    def __init__(self, service_cols: list[str] | None = None) -> None:
        self.service_cols = service_cols or SERVICE_COLS

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> ServiceCountTransformer:
        """No-op fit — stateless transformer.

        Args:
            X: Input DataFrame.
            y: Ignored.

        Returns:
            self
        """
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Add ``total_services`` column.

        Args:
            X: DataFrame containing service indicator columns.

        Returns:
            DataFrame with ``total_services`` appended.
        """
        X = X.copy()
        present_cols = [c for c in self.service_cols if c in X.columns]
        X["total_services"] = (X[present_cols] == "Yes").sum(axis=1).astype(int)
        return X
