"""Integration tests for the /health and /ready endpoints."""

from __future__ import annotations

import pytest


class TestHealthEndpoint:
    """Tests for GET /health."""

    def test_health_returns_200_when_model_loaded(self, test_client) -> None:
        """Health endpoint should return 200 when model is loaded."""
        response = test_client.get("/health")
        assert response.status_code == 200

    def test_health_response_matches_schema(self, test_client) -> None:
        """Response JSON should match the HealthResponse schema."""
        response = test_client.get("/health")
        data = response.json()
        assert "status" in data
        assert "model_loaded" in data
        assert "model_version" in data
        assert "uptime_seconds" in data

    def test_health_status_is_healthy(self, test_client) -> None:
        """Status should be 'healthy' when model is loaded."""
        response = test_client.get("/health")
        data = response.json()
        assert data["status"] == "healthy"
        assert data["model_loaded"] is True

    def test_health_has_model_version(self, test_client) -> None:
        """model_version should be a non-null string when loaded."""
        response = test_client.get("/health")
        data = response.json()
        assert data["model_version"] is not None
        assert isinstance(data["model_version"], str)

    def test_health_uptime_is_positive(self, test_client) -> None:
        """uptime_seconds should be a non-negative number."""
        response = test_client.get("/health")
        data = response.json()
        assert data["uptime_seconds"] >= 0


class TestReadyEndpoint:
    """Tests for GET /ready.

    Note: In test mode, the DB connection check may fail (no real PostgreSQL),
    so /ready may return 503 with 'degraded' status. We test the structure.
    """

    def test_ready_returns_valid_response(self, test_client) -> None:
        """Ready endpoint should return a parseable JSON response."""
        response = test_client.get("/ready")
        data = response.json()
        assert "status" in data
        assert data["status"] in ("healthy", "degraded", "unhealthy")

    def test_ready_response_has_model_info(self, test_client) -> None:
        """Response should contain model_loaded field."""
        response = test_client.get("/ready")
        data = response.json()
        assert "model_loaded" in data
        assert isinstance(data["model_loaded"], bool)
