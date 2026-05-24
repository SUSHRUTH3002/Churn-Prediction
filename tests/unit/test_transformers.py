"""Unit tests for custom sklearn transformers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features.transformers import (
    ChargesRatioTransformer,
    ServiceCountTransformer,
    TenureGroupTransformer,
)


class TestTenureGroupTransformer:
    """Tests for TenureGroupTransformer."""

    def test_bins_tenure_zero(self) -> None:
        """tenure=0 should map to '0-1yr'."""
        df = pd.DataFrame({"tenure": [0]})
        result = TenureGroupTransformer().fit_transform(df)
        assert result["tenure_group"].iloc[0] == "0-1yr"

    def test_bins_tenure_12(self) -> None:
        """tenure=12 (boundary) should map to '0-1yr'."""
        df = pd.DataFrame({"tenure": [12]})
        result = TenureGroupTransformer().fit_transform(df)
        assert result["tenure_group"].iloc[0] == "0-1yr"

    def test_bins_tenure_24(self) -> None:
        """tenure=24 should map to '2-3yr' (13-24 → '1-2yr', 24 is in bin (12,24])."""
        df = pd.DataFrame({"tenure": [24]})
        result = TenureGroupTransformer().fit_transform(df)
        assert result["tenure_group"].iloc[0] == "1-2yr"

    def test_bins_tenure_61(self) -> None:
        """tenure=61 should map to '5+yr'."""
        df = pd.DataFrame({"tenure": [61]})
        result = TenureGroupTransformer().fit_transform(df)
        assert result["tenure_group"].iloc[0] == "5+yr"

    def test_does_not_mutate_input(self) -> None:
        """Original DataFrame should not be modified."""
        df = pd.DataFrame({"tenure": [10, 30]})
        original_cols = list(df.columns)
        TenureGroupTransformer().fit_transform(df)
        assert list(df.columns) == original_cols

    def test_multiple_values(self) -> None:
        """Test a range of tenures produce valid groups."""
        df = pd.DataFrame({"tenure": [0, 6, 13, 25, 37, 49, 60, 72]})
        result = TenureGroupTransformer().fit_transform(df)
        assert "tenure_group" in result.columns
        assert len(result) == 8
        # All values should be one of the defined labels
        valid = {"0-1yr", "1-2yr", "2-3yr", "3-4yr", "4-5yr", "5+yr"}
        assert set(result["tenure_group"].unique()).issubset(valid)


class TestChargesRatioTransformer:
    """Tests for ChargesRatioTransformer."""

    def test_creates_expected_columns(self) -> None:
        """Output should contain charges_ratio and avg_monthly_charges."""
        df = pd.DataFrame(
            {"MonthlyCharges": [70.0], "TotalCharges": [1500.0], "tenure": [24]}
        )
        result = ChargesRatioTransformer().fit_transform(df)
        assert "charges_ratio" in result.columns
        assert "avg_monthly_charges" in result.columns

    def test_zero_total_charges(self) -> None:
        """Should handle TotalCharges=0 without division error."""
        df = pd.DataFrame(
            {"MonthlyCharges": [50.0], "TotalCharges": [0.0], "tenure": [0]}
        )
        result = ChargesRatioTransformer().fit_transform(df)
        assert np.isfinite(result["charges_ratio"].iloc[0])
        assert np.isfinite(result["avg_monthly_charges"].iloc[0])

    def test_nan_total_charges(self) -> None:
        """NaN TotalCharges should be treated as 0."""
        df = pd.DataFrame(
            {"MonthlyCharges": [50.0], "TotalCharges": [np.nan], "tenure": [5]}
        )
        result = ChargesRatioTransformer().fit_transform(df)
        assert np.isfinite(result["charges_ratio"].iloc[0])

    def test_does_not_mutate_input(self) -> None:
        df = pd.DataFrame(
            {"MonthlyCharges": [70.0], "TotalCharges": [1500.0], "tenure": [24]}
        )
        original_cols = list(df.columns)
        ChargesRatioTransformer().fit_transform(df)
        assert list(df.columns) == original_cols


class TestServiceCountTransformer:
    """Tests for ServiceCountTransformer."""

    def test_counts_yes_values(self) -> None:
        """Should count only 'Yes' values across service columns."""
        df = pd.DataFrame(
            {
                "PhoneService": ["Yes"],
                "OnlineSecurity": ["No"],
                "OnlineBackup": ["Yes"],
                "DeviceProtection": ["No internet service"],
                "TechSupport": ["Yes"],
                "StreamingTV": ["No"],
                "StreamingMovies": ["Yes"],
            }
        )
        result = ServiceCountTransformer().fit_transform(df)
        assert result["total_services"].iloc[0] == 4

    def test_all_no(self) -> None:
        """Zero active services."""
        df = pd.DataFrame(
            {
                "PhoneService": ["No"],
                "OnlineSecurity": ["No"],
                "OnlineBackup": ["No"],
                "DeviceProtection": ["No"],
                "TechSupport": ["No"],
                "StreamingTV": ["No"],
                "StreamingMovies": ["No"],
            }
        )
        result = ServiceCountTransformer().fit_transform(df)
        assert result["total_services"].iloc[0] == 0

    def test_all_yes(self) -> None:
        """All services active."""
        df = pd.DataFrame(
            {
                "PhoneService": ["Yes"],
                "OnlineSecurity": ["Yes"],
                "OnlineBackup": ["Yes"],
                "DeviceProtection": ["Yes"],
                "TechSupport": ["Yes"],
                "StreamingTV": ["Yes"],
                "StreamingMovies": ["Yes"],
            }
        )
        result = ServiceCountTransformer().fit_transform(df)
        assert result["total_services"].iloc[0] == 7

    def test_missing_columns_graceful(self) -> None:
        """Should handle missing service columns without error."""
        df = pd.DataFrame({"PhoneService": ["Yes"], "SomeOther": [1]})
        result = ServiceCountTransformer().fit_transform(df)
        assert result["total_services"].iloc[0] == 1

    def test_does_not_mutate_input(self) -> None:
        df = pd.DataFrame({"PhoneService": ["Yes"], "OnlineSecurity": ["No"]})
        original_cols = list(df.columns)
        ServiceCountTransformer().fit_transform(df)
        assert list(df.columns) == original_cols
