"""Pydantic v2 request/response models for the churn prediction API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class CustomerFeatures(BaseModel):
    """Input features for a single customer churn prediction.

    All 19 feature fields from the Telco Customer Churn dataset.
    """

    gender: Literal["Male", "Female"]
    SeniorCitizen: Literal[0, 1]
    Partner: Literal["Yes", "No"]
    Dependents: Literal["Yes", "No"]
    tenure: int = Field(..., ge=0, le=100, description="Months as customer")
    PhoneService: Literal["Yes", "No"]
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: Literal["Yes", "No", "No internet service"]
    OnlineBackup: Literal["Yes", "No", "No internet service"]
    DeviceProtection: Literal["Yes", "No", "No internet service"]
    TechSupport: Literal["Yes", "No", "No internet service"]
    StreamingTV: Literal["Yes", "No", "No internet service"]
    StreamingMovies: Literal["Yes", "No", "No internet service"]
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: Literal["Yes", "No"]
    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ]
    MonthlyCharges: float = Field(..., ge=0, le=200, description="Monthly charge amount")
    TotalCharges: float = Field(..., ge=0, description="Total charges to date")

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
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
        }
    )


class ChurnPrediction(BaseModel):
    """Response model for a single churn prediction."""

    customer_id: str | None = None
    churn_probability: float = Field(..., ge=0, le=1)
    will_churn: bool
    risk_tier: Literal["low", "medium", "high"]
    model_version: str
    prediction_id: str


class BatchPredictionRequest(BaseModel):
    """Request model for batch churn predictions."""

    customers: list[CustomerFeatures] = Field(..., min_length=1, max_length=1000)


class BatchPredictionResponse(BaseModel):
    """Response model for batch churn predictions."""

    predictions: list[ChurnPrediction]
    total: int
    model_version: str


class HealthResponse(BaseModel):
    """Response model for health check endpoints."""

    status: Literal["healthy", "degraded", "unhealthy"]
    model_loaded: bool
    model_version: str | None = None
    uptime_seconds: float
