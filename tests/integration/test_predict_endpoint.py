"""Integration tests for the /predict and /predict/batch endpoints."""

from __future__ import annotations

import pytest


class TestPredictEndpoint:
    """Tests for POST /predict."""

    def test_predict_returns_200(self, test_client, sample_customer: dict) -> None:
        """POST /predict with valid input should return 200."""
        response = test_client.post("/predict", json=sample_customer)
        assert response.status_code == 200

    def test_predict_response_has_probability(self, test_client, sample_customer: dict) -> None:
        """Response should contain churn_probability in [0, 1]."""
        response = test_client.post("/predict", json=sample_customer)
        data = response.json()
        assert "churn_probability" in data
        assert 0.0 <= data["churn_probability"] <= 1.0

    def test_predict_response_has_risk_tier(self, test_client, sample_customer: dict) -> None:
        """Response should contain a valid risk_tier."""
        response = test_client.post("/predict", json=sample_customer)
        data = response.json()
        assert data["risk_tier"] in ("low", "medium", "high")

    def test_predict_response_has_prediction_id(
        self, test_client, sample_customer: dict
    ) -> None:
        """Response should contain a prediction_id string."""
        response = test_client.post("/predict", json=sample_customer)
        data = response.json()
        assert "prediction_id" in data
        assert isinstance(data["prediction_id"], str)
        assert len(data["prediction_id"]) > 0

    def test_predict_response_has_model_version(
        self, test_client, sample_customer: dict
    ) -> None:
        """Response should contain model_version."""
        response = test_client.post("/predict", json=sample_customer)
        data = response.json()
        assert "model_version" in data

    def test_predict_invalid_tenure_returns_422(self, test_client, sample_customer: dict) -> None:
        """Negative tenure should return 422 validation error."""
        sample_customer["tenure"] = -1
        response = test_client.post("/predict", json=sample_customer)
        assert response.status_code == 422

    def test_predict_invalid_gender_returns_422(
        self, test_client, sample_customer: dict
    ) -> None:
        """Invalid gender value should return 422."""
        sample_customer["gender"] = "Unknown"
        response = test_client.post("/predict", json=sample_customer)
        assert response.status_code == 422

    def test_predict_missing_field_returns_422(self, test_client) -> None:
        """Incomplete request body should return 422."""
        response = test_client.post("/predict", json={"gender": "Male"})
        assert response.status_code == 422

    def test_predict_has_request_id_header(self, test_client, sample_customer: dict) -> None:
        """Response should include X-Request-ID header."""
        response = test_client.post("/predict", json=sample_customer)
        assert "x-request-id" in response.headers

    def test_predict_passes_through_request_id(
        self, test_client, sample_customer: dict
    ) -> None:
        """Custom X-Request-ID should be passed through."""
        custom_id = "test-request-12345"
        response = test_client.post(
            "/predict",
            json=sample_customer,
            headers={"X-Request-ID": custom_id},
        )
        assert response.headers.get("x-request-id") == custom_id


class TestBatchPredictEndpoint:
    """Tests for POST /predict/batch."""

    def test_batch_returns_200(self, test_client, sample_customer: dict) -> None:
        """Batch endpoint should return 200 with valid input."""
        payload = {"customers": [sample_customer, sample_customer]}
        response = test_client.post("/predict/batch", json=payload)
        assert response.status_code == 200

    def test_batch_response_count_matches(self, test_client, sample_customer: dict) -> None:
        """Response total should match the number of input customers."""
        customers = [sample_customer] * 5
        response = test_client.post("/predict/batch", json={"customers": customers})
        data = response.json()
        assert data["total"] == 5
        assert len(data["predictions"]) == 5

    def test_batch_predictions_have_probabilities(
        self, test_client, sample_customer: dict
    ) -> None:
        """Each prediction in batch should have valid probability."""
        customers = [sample_customer] * 3
        response = test_client.post("/predict/batch", json={"customers": customers})
        data = response.json()
        for pred in data["predictions"]:
            assert 0.0 <= pred["churn_probability"] <= 1.0

    def test_batch_empty_returns_422(self, test_client) -> None:
        """Empty customer list should return 422."""
        response = test_client.post("/predict/batch", json={"customers": []})
        assert response.status_code == 422

    def test_batch_has_model_version(self, test_client, sample_customer: dict) -> None:
        """Batch response should include model_version."""
        response = test_client.post(
            "/predict/batch", json={"customers": [sample_customer]}
        )
        data = response.json()
        assert "model_version" in data
        assert isinstance(data["model_version"], str)
