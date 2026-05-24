"""Custom Prometheus metrics for the churn prediction API."""

from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram

# ── Prediction metrics ────────────────────────────────────────────────────

PREDICTION_COUNTER = Counter(
    "churn_predictions_total",
    "Total number of churn predictions served",
    ["risk_tier", "model_version"],
)

CHURN_PROBABILITY_HISTOGRAM = Histogram(
    "churn_probability",
    "Distribution of predicted churn probabilities",
    buckets=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
)

BATCH_SIZE_HISTOGRAM = Histogram(
    "churn_batch_size",
    "Size of batch prediction requests",
    buckets=[1, 5, 10, 50, 100, 500, 1000],
)

# ── Model lifecycle metrics ───────────────────────────────────────────────

MODEL_LOAD_TIME = Gauge(
    "model_load_time_seconds",
    "Time taken to load model from the MLflow registry",
)

MODEL_VERSION_INFO = Gauge(
    "model_version_info",
    "Currently loaded model version (label-based)",
    ["model_name", "model_version"],
)

# ── Drift detection metrics ───────────────────────────────────────────────

DRIFT_DETECTED = Gauge(
    "data_drift_detected",
    "1 if data drift detected in the latest check, 0 otherwise",
)

DRIFTED_COLUMNS_COUNT = Gauge(
    "drifted_columns_count",
    "Number of columns with detected drift",
)

DRIFT_SHARE = Gauge(
    "drift_share_of_columns",
    "Fraction of columns with detected drift",
)


def record_prediction(probability: float, risk_tier: str, model_version: str) -> None:
    """Record metrics for a single prediction.

    Args:
        probability: Predicted churn probability.
        risk_tier: Risk tier label (low/medium/high).
        model_version: Model version string.
    """
    PREDICTION_COUNTER.labels(risk_tier=risk_tier, model_version=model_version).inc()
    CHURN_PROBABILITY_HISTOGRAM.observe(probability)


def record_model_load(load_time_seconds: float, model_name: str, model_version: str) -> None:
    """Record model loading metrics.

    Args:
        load_time_seconds: Time taken to load the model.
        model_name: Registered model name.
        model_version: Model version/stage string.
    """
    MODEL_LOAD_TIME.set(load_time_seconds)
    MODEL_VERSION_INFO.labels(model_name=model_name, model_version=model_version).set(1)


def record_drift(drift_detected: bool, drifted_count: int, drift_share: float) -> None:
    """Record drift detection metrics.

    Args:
        drift_detected: Whether drift was detected.
        drifted_count: Number of drifted columns.
        drift_share: Fraction of columns drifted.
    """
    DRIFT_DETECTED.set(1 if drift_detected else 0)
    DRIFTED_COLUMNS_COUNT.set(drifted_count)
    DRIFT_SHARE.set(drift_share)
