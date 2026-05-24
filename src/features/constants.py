"""Column constants for the churn dataset."""

from __future__ import annotations

NUMERIC_COLS: list[str] = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "SeniorCitizen",
]

CATEGORICAL_COLS: list[str] = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]

TARGET_COL: str = "Churn"
ID_COL: str = "customerID"
DROP_COLS: list[str] = ["customerID"]

SERVICE_COLS: list[str] = [
    "PhoneService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

ALL_FEATURE_COLS: list[str] = NUMERIC_COLS + CATEGORICAL_COLS

EXPECTED_COLS: list[str] = [ID_COL] + ALL_FEATURE_COLS + [TARGET_COL]
