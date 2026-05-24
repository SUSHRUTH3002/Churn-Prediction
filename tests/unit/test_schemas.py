"""Unit tests for Pydantic API schemas."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from src.api.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    ChurnPrediction,
    CustomerFeatures,
    HealthResponse,
)


class TestCustomerFeatures:
    """Tests for the CustomerFeatures schema."""

    def test_valid_customer(self, sample_customer: dict) -> None:
        """Valid customer dict should parse without error."""
        customer = CustomerFeatures(**sample_customer)
        assert customer.tenure == 24
        assert customer.gender == "Male"

    def test_invalid_gender(self, sample_customer: dict) -> None:
        """Invalid gender value should raise ValidationError."""
        sample_customer["gender"] = "Unknown"
        with pytest.raises(ValidationError):
            CustomerFeatures(**sample_customer)

    def test_negative_tenure(self, sample_customer: dict) -> None:
        """Negative tenure should raise ValidationError."""
        sample_customer["tenure"] = -1
        with pytest.raises(ValidationError):
            CustomerFeatures(**sample_customer)

    def test_tenure_over_max(self, sample_customer: dict) -> None:
        """tenure > 100 should raise ValidationError."""
        sample_customer["tenure"] = 101
        with pytest.raises(ValidationError):
            CustomerFeatures(**sample_customer)

    def test_negative_monthly_charges(self, sample_customer: dict) -> None:
        """Negative MonthlyCharges should raise ValidationError."""
        sample_customer["MonthlyCharges"] = -10.0
        with pytest.raises(ValidationError):
            CustomerFeatures(**sample_customer)

    def test_monthly_charges_over_max(self, sample_customer: dict) -> None:
        """MonthlyCharges > 200 should raise ValidationError."""
        sample_customer["MonthlyCharges"] = 250.0
        with pytest.raises(ValidationError):
            CustomerFeatures(**sample_customer)

    def test_negative_total_charges(self, sample_customer: dict) -> None:
        """Negative TotalCharges should raise ValidationError."""
        sample_customer["TotalCharges"] = -5.0
        with pytest.raises(ValidationError):
            CustomerFeatures(**sample_customer)

    def test_invalid_contract(self, sample_customer: dict) -> None:
        """Invalid contract type should raise ValidationError."""
        sample_customer["Contract"] = "Three year"
        with pytest.raises(ValidationError):
            CustomerFeatures(**sample_customer)

    def test_invalid_senior_citizen(self, sample_customer: dict) -> None:
        """SeniorCitizen must be 0 or 1."""
        sample_customer["SeniorCitizen"] = 2
        with pytest.raises(ValidationError):
            CustomerFeatures(**sample_customer)

    def test_missing_required_field(self) -> None:
        """Omitting a required field should raise ValidationError."""
        with pytest.raises(ValidationError):
            CustomerFeatures(gender="Male", SeniorCitizen=0)

    def test_json_serialisation_roundtrip(self, sample_customer: dict) -> None:
        """Schema should survive JSON serialisation and deserialisation."""
        customer = CustomerFeatures(**sample_customer)
        json_str = customer.model_dump_json()
        restored = CustomerFeatures.model_validate_json(json_str)
        assert restored.tenure == customer.tenure
        assert restored.MonthlyCharges == customer.MonthlyCharges


class TestChurnPrediction:
    """Tests for the ChurnPrediction response schema."""

    def test_valid_prediction(self) -> None:
        """Valid prediction data should parse correctly."""
        pred = ChurnPrediction(
            customer_id=None,
            churn_probability=0.75,
            will_churn=True,
            risk_tier="high",
            model_version="churn_model/Production",
            prediction_id="abc-123",
        )
        assert pred.churn_probability == 0.75
        assert pred.risk_tier == "high"

    def test_invalid_risk_tier(self) -> None:
        """Invalid risk_tier should raise ValidationError."""
        with pytest.raises(ValidationError):
            ChurnPrediction(
                churn_probability=0.5,
                will_churn=True,
                risk_tier="extreme",
                model_version="v1",
                prediction_id="x",
            )

    def test_probability_out_of_range(self) -> None:
        """Probability > 1 should raise ValidationError."""
        with pytest.raises(ValidationError):
            ChurnPrediction(
                churn_probability=1.5,
                will_churn=True,
                risk_tier="high",
                model_version="v1",
                prediction_id="x",
            )


class TestBatchPredictionRequest:
    """Tests for the BatchPredictionRequest schema."""

    def test_empty_batch_rejected(self) -> None:
        """Empty customer list should raise ValidationError."""
        with pytest.raises(ValidationError):
            BatchPredictionRequest(customers=[])

    def test_valid_batch(self, sample_customer: dict) -> None:
        """Batch with valid customers should parse correctly."""
        batch = BatchPredictionRequest(customers=[sample_customer, sample_customer])
        assert len(batch.customers) == 2


class TestHealthResponse:
    """Tests for the HealthResponse schema."""

    def test_healthy_response(self) -> None:
        """Valid healthy response should parse."""
        resp = HealthResponse(
            status="healthy",
            model_loaded=True,
            model_version="v1",
            uptime_seconds=123.4,
        )
        assert resp.status == "healthy"

    def test_unhealthy_without_model_version(self) -> None:
        """Unhealthy response can have None model_version."""
        resp = HealthResponse(
            status="unhealthy",
            model_loaded=False,
            model_version=None,
            uptime_seconds=0.0,
        )
        assert resp.model_version is None
