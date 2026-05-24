"""Shared pytest fixtures for unit and integration tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src.features.constants import (
    CATEGORICAL_COLS,
    NUMERIC_COLS,
    SERVICE_COLS,
    TARGET_COL,
)
from src.features.pipeline import build_pipeline


def _generate_sample_rows(n: int = 100, seed: int = 42) -> pd.DataFrame:
    """Generate a realistic synthetic churn DataFrame."""
    rng = np.random.RandomState(seed)

    data = {
        "customerID": [f"CUST-{i:04d}" for i in range(n)],
        "gender": rng.choice(["Male", "Female"], n),
        "SeniorCitizen": rng.choice([0, 1], n, p=[0.84, 0.16]),
        "Partner": rng.choice(["Yes", "No"], n),
        "Dependents": rng.choice(["Yes", "No"], n),
        "tenure": rng.randint(0, 73, n),
        "PhoneService": rng.choice(["Yes", "No"], n, p=[0.9, 0.1]),
        "MultipleLines": rng.choice(["Yes", "No", "No phone service"], n),
        "InternetService": rng.choice(["DSL", "Fiber optic", "No"], n),
        "OnlineSecurity": rng.choice(["Yes", "No", "No internet service"], n),
        "OnlineBackup": rng.choice(["Yes", "No", "No internet service"], n),
        "DeviceProtection": rng.choice(["Yes", "No", "No internet service"], n),
        "TechSupport": rng.choice(["Yes", "No", "No internet service"], n),
        "StreamingTV": rng.choice(["Yes", "No", "No internet service"], n),
        "StreamingMovies": rng.choice(["Yes", "No", "No internet service"], n),
        "Contract": rng.choice(["Month-to-month", "One year", "Two year"], n),
        "PaperlessBilling": rng.choice(["Yes", "No"], n),
        "PaymentMethod": rng.choice(
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ],
            n,
        ),
        "MonthlyCharges": rng.uniform(18, 120, n).round(2),
        "TotalCharges": rng.uniform(18, 8700, n).round(2),
        "Churn": rng.choice([0, 1], n, p=[0.73, 0.27]),
    }
    return pd.DataFrame(data)


@pytest.fixture()
def sample_dataframe() -> pd.DataFrame:
    """Return a DataFrame with 100 rows of realistic churn data."""
    return _generate_sample_rows(n=100)


@pytest.fixture()
def sample_features(sample_dataframe: pd.DataFrame) -> pd.DataFrame:
    """Return feature columns only (no target, no customerID)."""
    return sample_dataframe.drop(columns=[TARGET_COL, "customerID"])


@pytest.fixture()
def sample_target(sample_dataframe: pd.DataFrame) -> pd.Series:
    """Return the target series."""
    return sample_dataframe[TARGET_COL]


@pytest.fixture()
def sample_customer() -> dict:
    """Return a single valid customer features dictionary."""
    return {
        "gender": "Male",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 24,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "Yes",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 79.85,
        "TotalCharges": 1889.5,
    }


@pytest.fixture()
def mock_pipeline(sample_features: pd.DataFrame, sample_target: pd.Series) -> object:
    """Build and fit a minimal pipeline on sample data."""
    model = LogisticRegression(max_iter=200, random_state=42)
    pipeline = build_pipeline(model=model)
    pipeline.fit(sample_features, sample_target)
    return pipeline


@pytest.fixture()
def mock_model_service(mock_pipeline):
    """Create a ModelService with a pre-fitted mock pipeline.

    This avoids needing MLflow or a real model registry for tests.
    """
    from src.api.dependencies import ModelService

    service = ModelService()
    service._model = mock_pipeline
    service._model_version = "test/mock-v1"
    service._load_time = 0.01
    return service


@pytest.fixture()
def test_client(mock_model_service):
    """Create a FastAPI TestClient with the mock model injected.

    Uses a synchronous TestClient for integration tests.
    Database dependency is overridden with a no-op to avoid
    needing a real PostgreSQL instance.
    """
    from unittest.mock import MagicMock

    from fastapi.testclient import TestClient

    from src.api.dependencies import get_db, get_model_service, set_model_service
    from src.api.main import create_app

    set_model_service(mock_model_service)

    app = create_app()

    # Override dependencies
    app.dependency_overrides[get_model_service] = lambda: mock_model_service

    # Mock DB session that does nothing
    def _mock_db():
        mock_db = MagicMock()
        try:
            yield mock_db
        finally:
            pass

    app.dependency_overrides[get_db] = _mock_db

    with TestClient(app) as client:
        yield client

