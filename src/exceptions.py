"""Custom exception types for the churn prediction platform."""

from __future__ import annotations


class ChurnPlatformError(Exception):
    """Base exception for the churn platform."""


class ModelNotLoadedError(ChurnPlatformError):
    """Raised when inference is attempted but no model is loaded."""


class DataValidationError(ChurnPlatformError):
    """Raised when input data fails schema or quality validation."""


class PredictionError(ChurnPlatformError):
    """Raised when model inference fails."""
